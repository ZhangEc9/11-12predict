"""Near-horizon (M->M+1) LightGBM and rule-heavy blend experiment for November.

This is deliberately independent from the far-horizon December ranker.  It
uses historical next-month labels only, validates on Aug/Sep/Oct, then fits a
single October-cutoff model and writes separate November candidates for pure
LightGBM and each requested rule-heavy rank blend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from time_decay_model import load_customer_counties, load_daily_orders, macro_f1
try:
    from data_paths import SKU_DETAIL_PATH as DATA_SKU_DETAIL_PATH, SUBMISSION_TEMPLATE_PATH
except ImportError:
    from .data_paths import SKU_DETAIL_PATH as DATA_SKU_DETAIL_PATH, SUBMISSION_TEMPLATE_PATH
from train_lgbm_ranker import (
    ASSOCIATION_POOL,
    K_COLD_START,
    K_HISTORY,
    NEGATIVES_PER_GROUP,
    PERSONAL_POOL,
    POPULAR_POOL,
    FEATURES as FAR_FEATURES,
    build_context as build_far_context,
    parse_dates,
)


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
TEMPLATE_PATH = SUBMISSION_TEMPLATE_PATH
RETURNS_PATH = PROJECT_ROOT / "outputs" / "returns_orders.csv"
SKU_DETAIL_PATH = DATA_SKU_DETAIL_PATH
FORECAST_CUTOFF = pd.Timestamp("2025-10-31")
# Earlier M->M+1 periods were materially less representative in prior
# experiments.  Keep June only to provide a second completed label window for
# the September validation; all remaining training/validation is July-Oct.
DEFAULT_SOURCES = "2025-06-30,2025-07-31,2025-08-31,2025-09-30"
DEFAULT_VALID = "2025-08-31,2025-09-30"
DEFAULT_RULE_WEIGHTS = "0.9,0.8,0.7"
TRAIN_SAMPLE_MODULO = 3
ORIGINAL_RULE_POOL = 24


# The far-horizon candidate and association features are retained, then we add
# the short-horizon customer/SKU aggregate, weekly/biweekly alignment and
# model-1 rule features below.  Every value is recomputed using only history
# available at the current cutoff.
FEATURES = FAR_FEATURES + [
    "pair_qty_7d", "pair_qty_90d", "pair_return_share",
    "customer_active_days", "customer_distinct_skus", "customer_qty_7d", "customer_qty_28d", "customer_qty_90d",
    "sku_active_days", "sku_qty_7d", "sku_qty_28d", "sku_qty_90d",
    "pair_target_dow_share", "customer_target_dow_share", "weekly_7_alignment", "weekly_14_alignment",
    "interval_near_7d", "interval_near_14d", "is_weekend", "is_mandatory", "is_new", "sku_growth_28",
    "h1_rule_score",
]


@dataclass
class NearContext:
    far: object
    pair_extra: dict[tuple[str, str], dict[str, float]]
    customer_extra: dict[str, dict[str, float]]
    sku_extra: dict[str, dict[str, float]]
    pair_dow_share: dict[tuple[str, str, int], float]
    customer_dow_share: dict[tuple[str, int], float]
    pair_return_share: dict[tuple[str, str], float]
    pair_return_qty: dict[tuple[str, str], float]
    sku_meta: dict[str, dict[str, float]]
    growth_top: list[str]
    rule_mode: str
    sku_codes: np.ndarray
    sku_position: dict[str, int]
    global_linear_score: np.ndarray
    recent_global_linear_score: np.ndarray
    county_linear_score: dict[str, np.ndarray]
    sku_growth_score: np.ndarray
    mandatory_score: np.ndarray
    new_score: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict M->M+1 November LightGBM and rule-heavy blend experiment.")
    parser.add_argument("--source-cutoffs", default=DEFAULT_SOURCES)
    parser.add_argument("--valid-cutoffs", default=DEFAULT_VALID)
    parser.add_argument("--rule-weights", default=DEFAULT_RULE_WEIGHTS, help="Rule rank weights, normally 0.9,0.8,0.7.")
    parser.add_argument(
        "--rule-mode", choices=["candidate_rule", "original_h1"], default="candidate_rule",
        help="candidate_rule is the prior compact rule; original_h1 reproduces the frozen model-1 full-SKU score.",
    )
    parser.add_argument("--recency-half-life-months", type=float, default=2.0)
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=40)
    parser.add_argument("--threads", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--prefix", default=None)
    return parser.parse_args()


def parse_weights(value: str) -> list[float]:
    weights = sorted(set(float(part.strip()) for part in value.split(",") if part.strip()), reverse=True)
    if not weights or any(weight <= 0 or weight >= 1 for weight in weights):
        raise ValueError("--rule-weights must contain values strictly between 0 and 1")
    return weights


def build_next_month_evaluation(
    daily: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]], pd.Period]:
    target_month = cutoff.to_period("M") + 1
    future = daily.loc[(daily["date"] >= target_month.start_time) & (daily["date"] <= target_month.end_time.normalize())]
    labels = future.groupby(["customer_id", "date"], as_index=False)["material_code"].agg(lambda values: set(values.astype(str)))
    labels["customer_id"] = labels["customer_id"].astype(str)
    labels["date_key"] = labels["date"].dt.strftime("%Y%m%d")
    targets = labels.rename(columns={"date": "target_date"})[["customer_id", "target_date"]]
    actual = {(customer, date_key): values for customer, date_key, values in zip(labels["customer_id"], labels["date_key"], labels["material_code"])}
    return targets, actual, target_month


def _scale(values: pd.Series) -> pd.Series:
    if values.empty:
        return values.astype(float)
    upper = float(values.quantile(0.99))
    return values.clip(lower=0) / max(upper, 1e-9)


def _scale_array(values: np.ndarray) -> np.ndarray:
    if not len(values):
        return values.astype(float)
    upper = float(np.quantile(values, 0.99))
    return np.clip(values / max(upper, 1e-9), 0.0, 1.0)


def load_sku_meta() -> dict[str, dict[str, float]]:
    detail = pd.read_csv(SKU_DETAIL_PATH, dtype="string")
    sku_col = "中可物料号"
    required = {sku_col, "GT必备SKU", "MINI必备SKU", "餐饮必备SKU", "新品"}
    if not required.issubset(detail.columns):
        raise ValueError("opt.sku_detail.csv is missing mandatory/new-SKU fields")
    detail = detail.drop_duplicates(sku_col).set_index(sku_col)
    mandatory = detail[["GT必备SKU", "MINI必备SKU", "餐饮必备SKU"]].notna().any(axis=1).astype(float)
    is_new = detail["新品"].notna().astype(float)
    return {str(sku): {"is_mandatory": float(mandatory.get(sku, 0.0)), "is_new": float(is_new.get(sku, 0.0))} for sku in detail.index}


def load_returns() -> pd.DataFrame:
    returns = pd.read_csv(RETURNS_PATH, usecols=["order_date", "customer_id", "material_code", "amount"], dtype={"customer_id": "string", "material_code": "string"}, encoding="utf-8-sig")
    returns["date"] = pd.to_datetime(returns["order_date"], errors="coerce")
    returns["amount"] = pd.to_numeric(returns["amount"], errors="coerce").abs()
    returns = returns.loc[returns["date"].notna() & returns["amount"].gt(0), ["customer_id", "material_code", "date", "amount"]]
    returns["customer_id"] = returns["customer_id"].astype(str)
    returns["material_code"] = returns["material_code"].astype(str)
    return returns


def build_context(
    daily: pd.DataFrame, returns: pd.DataFrame, counties: dict[str, str], sku_meta: dict[str, dict[str, float]], cutoff: pd.Timestamp,
    rule_mode: str,
) -> NearContext:
    far = build_far_context(daily, counties, cutoff)
    history = daily.loc[daily["date"] <= cutoff].copy()
    history["customer_id"] = history["customer_id"].astype(str)
    history["material_code"] = history["material_code"].astype(str)
    pairs = history.groupby(["customer_id", "material_code"], as_index=False).agg(pair_active_days=("date", "nunique"))
    for days in (7, 90):
        recent = history.loc[history["date"] > cutoff - pd.Timedelta(days=days)].groupby(["customer_id", "material_code"])["amount"].sum()
        pairs[f"pair_qty_{days}d"] = [float(recent.get((customer, sku), 0.0)) for customer, sku in zip(pairs["customer_id"], pairs["material_code"])]
    pair_extra = {
        (str(row.customer_id), str(row.material_code)): {"pair_qty_7d": float(row.pair_qty_7d), "pair_qty_90d": float(row.pair_qty_90d)}
        for row in pairs.itertuples(index=False)
    }

    customer = history.groupby("customer_id", as_index=False).agg(customer_active_days=("date", "nunique"), customer_distinct_skus=("material_code", "nunique"))
    for days in (7, 28, 90):
        recent = history.loc[history["date"] > cutoff - pd.Timedelta(days=days)].groupby("customer_id")["amount"].sum()
        customer[f"customer_qty_{days}d"] = customer["customer_id"].map(recent).fillna(0.0)
    customer_extra = {
        str(row.customer_id): {column: float(getattr(row, column)) for column in customer.columns if column != "customer_id"}
        for row in customer.itertuples(index=False)
    }

    sku = history.groupby("material_code", as_index=False).agg(sku_active_days=("date", "nunique"))
    for days in (7, 28, 56, 90):
        recent = history.loc[history["date"] > cutoff - pd.Timedelta(days=days)].groupby("material_code")["amount"].sum()
        sku[f"sku_qty_{days}d"] = sku["material_code"].map(recent).fillna(0.0)
    sku["sku_growth_28"] = _scale(sku["sku_qty_28d"] / np.maximum(sku["sku_qty_56d"] - sku["sku_qty_28d"], 1.0))
    sku_extra = {
        str(row.material_code): {column: float(getattr(row, column)) for column in sku.columns if column != "material_code"}
        for row in sku.itertuples(index=False)
    }

    dow = history.assign(dow=history["date"].dt.dayofweek)
    pair_dow_count = dow.groupby(["customer_id", "material_code", "dow"]).size()
    pair_total = dow.groupby(["customer_id", "material_code"]).size()
    pair_dow_share = {(str(customer), str(sku), int(day)): float(count / pair_total[(customer, sku)]) for (customer, sku, day), count in pair_dow_count.items()}
    customer_dow_count = dow.groupby(["customer_id", "dow"]).size()
    customer_total = dow.groupby("customer_id").size()
    customer_dow_share = {(str(customer), int(day)): float(count / customer_total[customer]) for (customer, day), count in customer_dow_count.items()}

    past_returns = returns.loc[returns["date"] <= cutoff].groupby(["customer_id", "material_code"])["amount"].sum()
    pair_return_qty = {(str(customer), str(sku)): float(amount) for (customer, sku), amount in past_returns.items()}
    pair_return_share = {
        key: float(past_returns.get(key, 0.0) / max(values["pair_qty_90d"] + past_returns.get(key, 0.0), 1.0))
        for key, values in pair_extra.items()
    }
    growth_top = sku.sort_values(["sku_growth_28", "material_code"], ascending=[False, True])["material_code"].astype(str).head(POPULAR_POOL).tolist()

    # Full-SKU linear scores precisely mirror the frozen model-1 score scale:
    # raw quantity features are 99th-percentile clipped, rather than the
    # logarithmic popularities used by the compact December-style rule.
    sku_codes = np.asarray(sorted(set(sku_meta) | set(history["material_code"].astype(str))), dtype=str)
    sku_position = {sku: index for index, sku in enumerate(sku_codes)}
    global_qty = history.groupby("material_code")["amount"].sum()
    recent_qty = history.loc[history["date"] > cutoff - pd.Timedelta(days=28)].groupby("material_code")["amount"].sum()
    global_linear_score = _scale_array(np.asarray([float(global_qty.get(sku, 0.0)) for sku in sku_codes]))
    recent_global_linear_score = _scale_array(np.asarray([float(recent_qty.get(sku, 0.0)) for sku in sku_codes]))
    county_linear_score: dict[str, np.ndarray] = {}
    for county, frame in history.assign(county_level=history["customer_id"].map(counties).fillna("<unknown>")).groupby("county_level", sort=False):
        quantity = frame.groupby("material_code")["amount"].sum()
        county_linear_score[str(county)] = _scale_array(np.asarray([float(quantity.get(sku, 0.0)) for sku in sku_codes]))
    sku_growth_score = np.asarray([float(sku_extra.get(sku, {}).get("sku_growth_28", 0.0)) for sku in sku_codes])
    mandatory_score = np.asarray([float(sku_meta.get(sku, {}).get("is_mandatory", 0.0)) for sku in sku_codes])
    new_score = np.asarray([float(sku_meta.get(sku, {}).get("is_new", 0.0)) for sku in sku_codes])
    return NearContext(
        far, pair_extra, customer_extra, sku_extra, pair_dow_share, customer_dow_share, pair_return_share, pair_return_qty,
        sku_meta, growth_top, rule_mode, sku_codes, sku_position, global_linear_score, recent_global_linear_score,
        county_linear_score, sku_growth_score, mandatory_score, new_score,
    )


def _base_personal(context: NearContext, customer: str, target: pd.Timestamp) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    pairs = context.far.pairs.get(customer)
    if pairs is None or pairs.empty:
        return {}, {}
    frame = pairs.copy()
    age = (target - frame["last_order_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
    repeat60 = np.log1p(frame["total_qty"].to_numpy(dtype=float)) * np.exp(-age / 60.0)
    frame["personal_score"] = repeat60 / max(float(repeat60.max()), 1e-9)
    interval = frame["median_interval_days"].to_numpy(dtype=float)
    cycle = np.zeros(len(frame), dtype=float)
    valid = interval > 0
    cycle[valid] = np.exp(-np.abs(age[valid] - interval[valid]) / np.maximum(interval[valid], 7.0))
    frame["age_days"] = age
    frame["cycle_score"] = cycle
    frame["trend_ratio"] = frame["qty_28d"].to_numpy(dtype=float) / np.maximum(frame["qty_56d"].to_numpy(dtype=float), 1.0)
    feature_values = {
        str(row.material_code): {
            "personal_score": float(row.personal_score), "log_total_qty": float(np.log1p(row.total_qty)),
            "age_days": float(row.age_days), "pair_active_days": float(row.pair_active_days),
            "cycle_score": float(row.cycle_score), "qty_28d": float(row.qty_28d),
            "qty_56d": float(row.qty_56d), "trend_ratio": float(row.trend_ratio),
            "median_interval_days": float(row.median_interval_days),
        }
        for row in frame.itertuples(index=False)
    }
    # Model-1 rule component: 30d amount decay, cycle bonus and return penalty.
    repeat30 = frame["total_qty"].to_numpy(dtype=float) * np.exp(-age / 30.0)
    repeat30 = repeat30 / max(float(repeat30.max()), 1e-9)
    return_share = np.asarray([context.pair_return_share.get((customer, str(sku)), 0.0) for sku in frame["material_code"]])
    rule_personal = 0.88 * repeat30 + 0.16 * cycle - 0.12 * return_share
    return feature_values, dict(zip(frame["material_code"].astype(str), rule_personal.astype(float)))


def _h1_rule_scores(context: NearContext, customer: str, target: pd.Timestamp, personal_rule: dict[str, float], universe: list[str]) -> dict[str, float]:
    snapshot = context.far.snapshot
    county = snapshot.customer_county.get(customer, "<unknown>")
    if not universe:
        raise ValueError("empty SKU universe")
    if not personal_rule:
        scores = {
            sku: 0.5 * snapshot.county_popularity.get(county, {}).get(sku, 0.0) + 0.5 * snapshot.global_recent_popularity.get(sku, 0.0)
            for sku in universe
        }
    else:
        scores = {
            sku: 0.10 * snapshot.global_popularity.get(sku, 0.0) + 0.08 * snapshot.county_popularity.get(county, {}).get(sku, 0.0)
            + 0.04 * context.sku_meta.get(sku, {}).get("is_mandatory", 0.0) + 0.01 * context.sku_meta.get(sku, {}).get("is_new", 0.0)
            + personal_rule.get(sku, 0.0)
            for sku in universe
        }
    # November's promotion layer is applied only for the final inference month;
    # earlier ordinary-month backtests deliberately do not invent a promotion.
    if target.month == 11:
        for sku in scores:
            growth = context.sku_extra.get(sku, {}).get("sku_growth_28", 0.0)
            scores[sku] += 0.06 * growth + 0.02 * context.sku_meta.get(sku, {}).get("is_mandatory", 0.0)
            if target.day <= 15:
                scores[sku] += 0.04 * growth
    return scores


def _original_h1_full_scores(context: NearContext, customer: str, target: pd.Timestamp) -> np.ndarray:
    """Reproduce the frozen model-1 score before taking its Top-K.

    This uses the original all-SKU linear scaling, 30-day quantity decay,
    return penalty, and November promotion layer.  It is intentionally kept
    separate from the compact candidate-rule score used by the prior blend.
    """
    county = context.far.snapshot.customer_county.get(customer, "<unknown>")
    county_score = context.county_linear_score.get(county, np.zeros(len(context.sku_codes), dtype=float))
    pairs = context.far.pairs.get(customer)
    if pairs is None or pairs.empty:
        scores = 0.5 * county_score + 0.5 * context.recent_global_linear_score + 1e-9 * context.global_linear_score
    else:
        scores = 0.10 * context.global_linear_score + 0.08 * county_score + 0.04 * context.mandatory_score + 0.01 * context.new_score
        frame = pairs.copy()
        age = (target - frame["last_order_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
        quantity = frame["total_qty"].to_numpy(dtype=float)
        repeat = quantity * np.exp(-age / 30.0)
        repeat /= max(float(repeat.max()), 1e-9)
        interval = frame["median_interval_days"].to_numpy(dtype=float)
        cycle = np.zeros(len(frame), dtype=float)
        valid = interval > 0
        cycle[valid] = np.exp(-np.abs(age[valid] - interval[valid]) / np.maximum(interval[valid], 7.0))
        returned = np.asarray([context.pair_return_qty.get((customer, str(sku)), 0.0) for sku in frame["material_code"]])
        penalty = returned / np.maximum(quantity + returned, 1.0)
        for sku, value in zip(frame["material_code"].astype(str), 0.88 * repeat + 0.16 * cycle - 0.12 * penalty):
            position = context.sku_position.get(sku)
            if position is not None:
                scores[position] += value
    if target.month == 11:
        scores = scores + 0.06 * context.sku_growth_score + 0.02 * context.mandatory_score
        if target.day <= 15:
            scores = scores + 0.04 * context.sku_growth_score
    return scores


def _alignment(age: float, period: float, width: float) -> float:
    if age <= 0:
        return 0.0
    residual = min(age % period, period - (age % period))
    return float(np.exp(-residual / width))


def candidate_rows(context: NearContext, customer: str, target: pd.Timestamp) -> tuple[list[dict[str, float]], list[str]]:
    far = context.far
    snapshot = far.snapshot
    county = snapshot.customer_county.get(customer, "<unknown>")
    personal, personal_rule = _base_personal(context, customer, target)
    ordered_personal = sorted(personal, key=lambda sku: (-personal[sku]["personal_score"], sku))[:PERSONAL_POOL]
    rule_personal = sorted(personal_rule, key=lambda sku: (-personal_rule[sku], sku))[:PERSONAL_POOL]
    last_indices = far.last_basket.get(customer, np.array([], dtype=int))
    last_set = set(last_indices.tolist())
    association = far.association[last_indices].max(axis=0) if len(last_indices) else np.zeros(len(far.sku_index), dtype=float)
    association_candidates = [snapshot.global_top[index] for index in np.argsort(-association)[:ASSOCIATION_POOL] if association[index] > 0]
    original_top: list[str] = []
    original_scores: np.ndarray | None = None
    if context.rule_mode == "original_h1":
        original_scores = _original_h1_full_scores(context, customer, target)
        original_top = [context.sku_codes[index] for index in np.argsort(-original_scores, kind="stable")[:ORIGINAL_RULE_POOL]]
    candidates = list(dict.fromkeys(
        ordered_personal + snapshot.county_top.get(county, [])[:POPULAR_POOL] + snapshot.global_top[:POPULAR_POOL]
        + snapshot.global_recent_top[:POPULAR_POOL] + association_candidates + rule_personal + context.growth_top + original_top
    ))
    if original_scores is None:
        rule_scores = _h1_rule_scores(context, customer, target, personal_rule, candidates)
    else:
        rule_scores = {sku: float(original_scores[context.sku_position[sku]]) for sku in candidates}
    dow = int(target.dayofweek)
    customer_values = context.customer_extra.get(customer, {})
    rows: list[dict[str, float]] = []
    for sku in candidates:
        base = {feature: 0.0 for feature in FEATURES}
        values = personal.get(sku, {})
        for feature in FAR_FEATURES:
            if feature in values:
                base[feature] = values[feature]
        index = far.sku_index.get(sku)
        base["county_popularity"] = float(snapshot.county_popularity.get(county, {}).get(sku, 0.0))
        base["global_popularity"] = float(snapshot.global_popularity.get(sku, 0.0))
        base["recent_global_popularity"] = float(snapshot.global_recent_popularity.get(sku, 0.0))
        base["association_score"] = float(association[index]) if index is not None else 0.0
        base["in_last_basket"] = float(index in last_set) if index is not None else 0.0
        base["target_dow"] = float(dow)
        base["target_day"] = float(target.day)
        base["days_ahead"] = float((target - far.cutoff).days)
        pair_values = context.pair_extra.get((customer, sku), {})
        sku_values = context.sku_extra.get(sku, {})
        interval = values.get("median_interval_days", 0.0)
        age = values.get("age_days", 0.0)
        base.update({
            "pair_qty_7d": pair_values.get("pair_qty_7d", 0.0), "pair_qty_90d": pair_values.get("pair_qty_90d", 0.0),
            "pair_return_share": context.pair_return_share.get((customer, sku), 0.0),
            "customer_active_days": customer_values.get("customer_active_days", 0.0),
            "customer_distinct_skus": customer_values.get("customer_distinct_skus", 0.0),
            "customer_qty_7d": customer_values.get("customer_qty_7d", 0.0),
            "customer_qty_28d": customer_values.get("customer_qty_28d", 0.0),
            "customer_qty_90d": customer_values.get("customer_qty_90d", 0.0),
            "sku_active_days": sku_values.get("sku_active_days", 0.0), "sku_qty_7d": sku_values.get("sku_qty_7d", 0.0),
            "sku_qty_28d": sku_values.get("sku_qty_28d", 0.0), "sku_qty_90d": sku_values.get("sku_qty_90d", 0.0),
            "pair_target_dow_share": context.pair_dow_share.get((customer, sku, dow), 0.0),
            "customer_target_dow_share": context.customer_dow_share.get((customer, dow), 0.0),
            "weekly_7_alignment": _alignment(age, 7.0, 1.5), "weekly_14_alignment": _alignment(age, 14.0, 2.0),
            "interval_near_7d": float(np.exp(-abs(interval - 7.0) / 7.0)) if interval > 0 else 0.0,
            "interval_near_14d": float(np.exp(-abs(interval - 14.0) / 14.0)) if interval > 0 else 0.0,
            "is_weekend": float(dow >= 5), "is_mandatory": context.sku_meta.get(sku, {}).get("is_mandatory", 0.0),
            "is_new": context.sku_meta.get(sku, {}).get("is_new", 0.0), "sku_growth_28": sku_values.get("sku_growth_28", 0.0),
            "h1_rule_score": rule_scores.get(sku, 0.0),
        })
        rows.append(base)
    return rows, candidates


def _sample_key(customer: str, target: pd.Timestamp) -> bool:
    digest = hashlib.blake2b(f"{customer}|{target:%Y%m%d}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little") % TRAIN_SAMPLE_MODULO == 0


def make_dataset(context: NearContext, targets: pd.DataFrame, actual: dict[tuple[str, str], set[str]], training: bool) -> tuple[pd.DataFrame, np.ndarray, list[int], float]:
    frames: list[pd.DataFrame] = []
    labels: list[int] = []
    groups: list[int] = []
    hits = total = 0
    for row in targets.itertuples(index=False):
        customer, target = str(row.customer_id), pd.Timestamp(row.target_date)
        if training and not _sample_key(customer, target):
            continue
        truth = actual[(customer, target.strftime("%Y%m%d"))]
        rows, candidates = candidate_rows(context, customer, target)
        hits += len(set(candidates) & truth)
        total += len(truth)
        label = np.asarray([int(sku in truth) for sku in candidates], dtype=np.int8)
        if training:
            positives = np.flatnonzero(label)
            if not len(positives):
                continue
            negative = np.flatnonzero(label == 0)
            hard_score = np.asarray([item["personal_score"] + 0.2 * item["h1_rule_score"] + 0.1 * item["association_score"] for item in rows])
            negative = negative[np.argsort(-hard_score[negative], kind="stable")[:NEGATIVES_PER_GROUP]]
            selected = np.sort(np.concatenate([positives, negative]))
            rows = [rows[index] for index in selected]
            label = label[selected]
        frames.append(pd.DataFrame(rows, columns=FEATURES))
        labels.extend(label.tolist())
        groups.append(len(label))
    if not frames:
        raise ValueError("no ranking groups were built")
    return pd.concat(frames, ignore_index=True), np.asarray(labels, dtype=np.int8), groups, hits / total if total else 0.0


def make_prediction_features(context: NearContext, targets: pd.DataFrame) -> tuple[pd.DataFrame, list[int], list[list[str]]]:
    frames: list[pd.DataFrame] = []
    groups: list[int] = []
    candidates: list[list[str]] = []
    for row in targets.itertuples(index=False):
        feature_rows, candidate_set = candidate_rows(context, str(row.customer_id), pd.Timestamp(row.target_date))
        frames.append(pd.DataFrame(feature_rows, columns=FEATURES))
        groups.append(len(candidate_set))
        candidates.append(candidate_set)
    return pd.concat(frames, ignore_index=True), groups, candidates


def candidate_recall(candidates: list[list[str]], targets: pd.DataFrame, actual: dict[tuple[str, str], set[str]]) -> float:
    """Candidate-pool upper bound using the already-built candidate sets."""
    hits = total = 0
    for row, candidate_set in zip(targets.itertuples(index=False), candidates):
        customer, target = str(row.customer_id), pd.Timestamp(row.target_date)
        truth = actual[(customer, target.strftime("%Y%m%d"))]
        hits += len(set(candidate_set) & truth)
        total += len(truth)
    return hits / total if total else 0.0


def rank_score(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.ones(len(values), dtype=float)
    ranks = pd.Series(values).rank(method="average", ascending=False).to_numpy(dtype=float)
    return 1.0 - (ranks - 1.0) / (len(values) - 1.0)


def group_scores(model: lgb.LGBMRanker, features: pd.DataFrame, groups: list[int]) -> list[np.ndarray]:
    raw = model.predict(features[FEATURES])
    result, offset = [], 0
    for size in groups:
        result.append(raw[offset:offset + size])
        offset += size
    return result


def predictions_from_scores(scores: list[np.ndarray], candidates: list[list[str]], targets: pd.DataFrame, context: NearContext) -> dict[tuple[str, str], list[str]]:
    answers: dict[tuple[str, str], list[str]] = {}
    for values, skus, target in zip(scores, candidates, targets.itertuples(index=False)):
        customer, date = str(target.customer_id), pd.Timestamp(target.target_date)
        # The original frozen H1 baseline used fixed K=8 even for cold starts.
        # Keep that policy in the original-H1 blend so its pure-rule output is
        # an apples-to-apples reconstruction of the baseline.
        k = K_HISTORY if context.rule_mode == "original_h1" else (
            K_COLD_START if context.far.snapshot.customer_active_days.get(customer, 0) == 0 else K_HISTORY
        )
        ordered = sorted(range(len(skus)), key=lambda index: (-values[index], skus[index]))
        answers[(customer, date.strftime("%Y%m%d"))] = [skus[index] for index in ordered[:k]]
    return answers


def fit(train_x: pd.DataFrame, train_y: np.ndarray, groups: list[int], sample_weights: np.ndarray, args: argparse.Namespace) -> lgb.LGBMRanker:
    model = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", learning_rate=0.05, n_estimators=args.n_estimators,
        num_leaves=args.num_leaves, min_child_samples=args.min_child_samples, subsample=0.8,
        colsample_bytree=0.9, reg_lambda=1.0, n_jobs=args.threads, random_state=args.seed, verbosity=-1,
    )
    model.fit(train_x[FEATURES], train_y, group=groups, sample_weight=sample_weights)
    return model


def collect_training(daily: pd.DataFrame, returns: pd.DataFrame, counties: dict[str, str], meta: dict[str, dict[str, float]], sources: pd.DatetimeIndex, available: pd.Timestamp, half_life: float, rule_mode: str, cache: dict) -> tuple[pd.DataFrame, np.ndarray, list[int], np.ndarray, list[dict[str, object]]]:
    eligible = [source for source in sources if source + pd.offsets.MonthEnd(1) <= available]
    if not eligible:
        raise ValueError(f"no completed M->M+1 labels at {available.date()}")
    frames: list[pd.DataFrame] = []; labels: list[np.ndarray] = []; groups: list[int] = []; weights: list[np.ndarray] = []; detail = []
    for source in eligible:
        if source not in cache:
            print(f"Preparing training cutoff {source.date()}...", flush=True)
            targets, actual, label_month = build_next_month_evaluation(daily, source)
            cache[source] = (*make_dataset(build_context(daily, returns, counties, meta, source, rule_mode), targets, actual, True), label_month)
        features, label, group_sizes, recall, label_month = cache[source]
        age = (available.year - label_month.year) * 12 + available.month - label_month.month
        weight = float(np.exp(-age / half_life))
        frames.append(features); labels.append(label); groups.extend(group_sizes); weights.append(np.full(len(label), weight, dtype=np.float32))
        detail.append({"source_cutoff": source.strftime("%Y-%m-%d"), "label_month": str(label_month), "sampled_groups": len(group_sizes), "candidate_recall": recall, "age_months": age, "sample_weight": weight})
    return pd.concat(frames, ignore_index=True), np.concatenate(labels), groups, np.concatenate(weights), detail


def write_submission(predictions: dict[tuple[str, str], list[str]], targets: pd.DataFrame, path: Path) -> None:
    output = targets[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = ["|".join(predictions[(str(customer), date)]) for customer, date in zip(output["customer_id"], output["recommend_date"])]
    if output["recommendations"].isna().any() or output.duplicated(["customer_id", "recommend_date"]).any():
        raise ValueError("invalid submission")
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    args = parse_args()
    if args.recency_half_life_months <= 0:
        raise ValueError("--recency-half-life-months must be positive")
    sources = parse_dates(args.source_cutoffs).sort_values()
    valid_cutoffs = parse_dates(args.valid_cutoffs).sort_values()
    if [date.strftime("%Y-%m") for date in valid_cutoffs] != ["2025-08", "2025-09"]:
        raise ValueError("validation must be 2025-08-31,2025-09-30 (targets Sep/Oct)")
    weights = parse_weights(args.rule_weights)
    if args.prefix is None:
        args.prefix = "h1_original_rule_lgbm" if args.rule_mode == "original_h1" else "h1_near_lgbm_rule_heavy"
    OUTPUT_DIR.mkdir(exist_ok=True)
    daily, returns, counties, meta = load_daily_orders(), load_returns(), load_customer_counties(), load_sku_meta()
    cache: dict = {}
    validation: list[dict[str, object]] = []

    for cutoff in valid_cutoffs:
        train_x, train_y, groups, sample_weights, detail = collect_training(daily, returns, counties, meta, sources, cutoff, args.recency_half_life_months, args.rule_mode, cache)
        print(f"Fitting {cutoff.date()} M->M+1 model on {len(groups):,} groups / {len(train_x):,} rows...", flush=True)
        model = fit(train_x, train_y, groups, sample_weights, args)
        targets, actual, target_month = build_next_month_evaluation(daily, cutoff)
        context = build_context(daily, returns, counties, meta, cutoff, args.rule_mode)
        features, prediction_groups, candidates = make_prediction_features(context, targets)
        lgbm_raw = group_scores(model, features, prediction_groups)
        lgbm_rank = [rank_score(values) for values in lgbm_raw]
        rule_rank = []
        offset = 0
        for size in prediction_groups:
            rule_rank.append(rank_score(features.iloc[offset:offset + size]["h1_rule_score"].to_numpy(dtype=float)))
            offset += size
        record: dict[str, object] = {
            "cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": str(target_month), "daily_samples": len(targets),
            "stores": int(targets["customer_id"].nunique()), "candidate_recall": candidate_recall(candidates, targets, actual),
            "training_windows": "|".join(item["source_cutoff"] for item in detail), "training_rows": len(train_x), "training_groups": len(groups),
            "rule_macro_f1": macro_f1(predictions_from_scores(rule_rank, candidates, targets, context), actual),
            "lgbm_macro_f1": macro_f1(predictions_from_scores(lgbm_rank, candidates, targets, context), actual),
        }
        for weight in weights:
            mix = [(1.0 - weight) * lgbm + weight * rule for lgbm, rule in zip(lgbm_rank, rule_rank)]
            record[f"blend_rule_weight_{weight:g}"] = macro_f1(predictions_from_scores(mix, candidates, targets, context), actual)
        validation.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    table = pd.DataFrame(validation)
    columns = ["rule_macro_f1", "lgbm_macro_f1"] + [f"blend_rule_weight_{weight:g}" for weight in weights]
    summary = {column: float(table[column].mean()) for column in columns}
    selected_column = max(columns, key=lambda column: summary[column])
    selected_weight = None if selected_column == "lgbm_macro_f1" else (1.0 if selected_column == "rule_macro_f1" else float(selected_column.rsplit("_", 1)[-1]))
    csv_path = OUTPUT_DIR / f"{args.prefix}_validation.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Final inference is written for every candidate, making the final fixed
    # answer score a transparent secondary check rather than silently choosing
    # a weight using November itself.
    train_x, train_y, groups, sample_weights, detail = collect_training(daily, returns, counties, meta, sources, FORECAST_CUTOFF, args.recency_half_life_months, args.rule_mode, cache)
    print(f"Fitting final October-cutoff model once on {len(groups):,} groups / {len(train_x):,} rows...", flush=True)
    model = fit(train_x, train_y, groups, sample_weights, args)
    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / f"{args.prefix}_20251031.txt"
    model.booster_.save_model(str(model_path))
    template = pd.read_csv(TEMPLATE_PATH, dtype="string")
    november = template.loc[template["recommend_date"].str.startswith("202511", na=False), ["customer_id", "recommend_date"]].copy()
    november["target_date"] = pd.to_datetime(november["recommend_date"], format="%Y%m%d")
    context = build_context(daily, returns, counties, meta, FORECAST_CUTOFF, args.rule_mode)
    features, prediction_groups, candidates = make_prediction_features(context, november[["customer_id", "target_date"]])
    lgbm_rank = [rank_score(values) for values in group_scores(model, features, prediction_groups)]
    rule_rank = []; offset = 0
    for size in prediction_groups:
        rule_rank.append(rank_score(features.iloc[offset:offset + size]["h1_rule_score"].to_numpy(dtype=float)))
        offset += size
    final_targets = november[["customer_id", "recommend_date", "target_date"]]
    outputs: list[dict[str, object]] = []
    candidates_to_write: list[tuple[str, list[np.ndarray]]] = [("pure_lgbm", lgbm_rank), ("pure_rule", rule_rank)]
    candidates_to_write += [(f"rule_w{weight:g}".replace(".", "p"), [(1.0 - weight) * lgbm + weight * rule for lgbm, rule in zip(lgbm_rank, rule_rank)]) for weight in weights]
    for label, scores in candidates_to_write:
        predictions = predictions_from_scores(scores, candidates, final_targets, context)
        path = OUTPUT_DIR / f"submission_november_{args.prefix}_{label}.csv"
        write_submission(predictions, final_targets, path)
        outputs.append({"label": label, "output": str(path.relative_to(ROOT)), "rows": len(november)})
        print(f"Wrote {label}: {path}", flush=True)

    report = {
        "protocol": "strict recent M->M+1 daily labels; Aug->Sep and Sep->Oct; sample F1 -> customer mean -> macro customer mean",
        "data_boundary": "Jan-Oct orders only; this script never reads the fixed Nov-Dec answer",
        "features": FEATURES,
        "rule_weights": weights,
        "rule_mode": args.rule_mode,
        "validation": validation,
        "equal_cutoff_means": summary,
        "selected_by_validation": {"column": selected_column, "rule_weight": selected_weight},
        "final_training": detail,
        "final_model": str(model_path.relative_to(ROOT)),
        "outputs": outputs,
        "note": "November promotion flags are present only during final November inference; historic ordinary-month validation cannot estimate a Double-11 effect without prior-year November data.",
    }
    report_path = OUTPUT_DIR / f"{args.prefix}_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validation CSV: {csv_path}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
