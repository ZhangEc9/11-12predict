"""Shared data loading, ranking, and Macro-F1 utilities for fixed-K forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from data_paths import COUNTY_PATH, ORDERS_PATH
except ImportError:  # package import from a notebook or verification script
    from .data_paths import COUNTY_PATH, ORDERS_PATH


ROOT = Path(__file__).resolve().parents[1]
# ``practice2`` keeps its own code and experiment outputs but shares the
# immutable training input with the parent project in this workspace.
DATA_ROOT = ROOT if (ROOT / "TRAIN_01_10").is_dir() else ROOT.parent
FIXED_K = 8
FALLBACK_POOL = 24
VALID_STATUSES = {"已完成", "报账完毕"}


@dataclass(frozen=True)
class ModelParams:
    decay_days: float = 30.0
    cycle_weight: float = 0.20
    trend_weight: float = 0.15
    county_weight: float = 0.10
    k: int = FIXED_K
    cold_start_k: int = 5
    cold_recent_weight: float = 0.20
    low_activity_day_threshold: int = 3
    personal_slots: int = 4
    fallback_weight: float = 0.30
    county_smoothing: float = 500.0


@dataclass
class Snapshot:
    pairs: pd.DataFrame
    customer_county: dict[str, str]
    customer_sku_count: dict[str, int]
    customer_active_days: dict[str, int]
    county_customer_count: dict[str, int]
    county_top: dict[str, list[str]]
    county_popularity: dict[str, dict[str, float]]
    global_top: list[str]
    global_popularity: dict[str, float]
    global_recent_top: list[str]
    global_recent_popularity: dict[str, float]


def load_daily_orders() -> pd.DataFrame:
    """Read raw valid orders and aggregate them to customer-SKU-day."""
    parts: list[pd.DataFrame] = []
    columns = ["order_date", "customer_id", "material_code", "amount", "order_stat"]
    for chunk in pd.read_csv(ORDERS_PATH, usecols=columns, dtype="string", chunksize=250_000):
        dates = pd.to_datetime(chunk["order_date"], format="%Y%m%d", errors="coerce")
        amount = pd.to_numeric(chunk["amount"], errors="coerce")
        valid = dates.notna() & chunk["order_stat"].isin(VALID_STATUSES) & amount.gt(0)
        valid &= chunk["customer_id"].notna() & chunk["material_code"].notna()
        if not valid.any():
            continue
        daily = pd.DataFrame({
            "customer_id": chunk.loc[valid, "customer_id"].astype(str),
            "material_code": chunk.loc[valid, "material_code"].astype(str),
            "date": dates.loc[valid],
            "amount": amount.loc[valid].astype("float64"),
        })
        parts.append(daily.groupby(["customer_id", "material_code", "date"], as_index=False)["amount"].sum())
    if not parts:
        raise ValueError("No valid positive orders were found.")
    return pd.concat(parts, ignore_index=True).groupby(["customer_id", "material_code", "date"], as_index=False)["amount"].sum()


def load_customer_counties() -> dict[str, str]:
    coords = pd.read_csv(COUNTY_PATH, dtype={"customer_code": "string", "county_level": "string"})
    coords = coords.drop_duplicates("customer_code").set_index("customer_code")["county_level"]
    return {str(customer): str(county) if pd.notna(county) else "<unknown>" for customer, county in coords.items()}


def build_snapshot(daily: pd.DataFrame, customer_county: dict[str, str], cutoff: pd.Timestamp) -> Snapshot:
    history = daily.loc[daily["date"] <= cutoff].copy()
    if history.empty:
        raise ValueError(f"No history exists at cutoff {cutoff.date()}")
    history["county_level"] = history["customer_id"].map(customer_county).fillna("<unknown>")
    pairs = history.groupby(["customer_id", "material_code"], as_index=False).agg(total_qty=("amount", "sum"), last_order_date=("date", "max"))
    customer_sku_count = pairs.groupby("customer_id")["material_code"].nunique().astype(int).to_dict()
    customer_active_days = history.groupby("customer_id")["date"].nunique().astype(int).to_dict()

    purchase_dates = history[["customer_id", "material_code", "date"]].drop_duplicates().sort_values(["customer_id", "material_code", "date"])
    purchase_dates["interval"] = purchase_dates.groupby(["customer_id", "material_code"])["date"].diff().dt.days
    intervals = purchase_dates.groupby(["customer_id", "material_code"], as_index=False)["interval"].median().rename(columns={"interval": "median_interval_days"})
    pairs = pairs.merge(intervals, on=["customer_id", "material_code"], how="left")
    pairs["median_interval_days"] = pairs["median_interval_days"].fillna(0.0)

    index = pd.MultiIndex.from_frame(pairs[["customer_id", "material_code"]])
    for days in (28, 56):
        recent = history.loc[history["date"] > cutoff - pd.Timedelta(days=days)]
        pairs[f"qty_{days}d"] = recent.groupby(["customer_id", "material_code"])["amount"].sum().reindex(index).fillna(0.0).to_numpy()

    county_sku = history.groupby(["county_level", "material_code"], as_index=False)["amount"].sum()
    county_sku["log_amount"] = np.log1p(county_sku["amount"])
    county_sku["popularity"] = county_sku["log_amount"] / county_sku.groupby("county_level")["log_amount"].transform("max")
    county_lookup = county_sku.set_index(["county_level", "material_code"])["amount"]
    pairs["county_level"] = pairs["customer_id"].map(customer_county).fillna("<unknown>")
    pairs["county_qty"] = [county_lookup.get((county, sku), 0.0) for county, sku in zip(pairs["county_level"], pairs["material_code"])]
    county_top = county_sku.sort_values(["county_level", "popularity", "material_code"], ascending=[True, False, True]).groupby("county_level")["material_code"].agg(list).to_dict()
    county_popularity = {
        str(county): dict(zip(frame["material_code"], frame["popularity"]))
        for county, frame in county_sku.groupby("county_level", sort=False)
    }
    county_customer_count = history.groupby("county_level")["customer_id"].nunique().astype(int).to_dict()

    global_sku = history.groupby("material_code", as_index=False)["amount"].sum()
    global_sku["log_amount"] = np.log1p(global_sku["amount"])
    global_sku["popularity"] = global_sku["log_amount"] / global_sku["log_amount"].max()
    global_sku = global_sku.sort_values(["popularity", "material_code"], ascending=[False, True])
    global_top = global_sku["material_code"].tolist()
    global_popularity = dict(zip(global_sku["material_code"], global_sku["popularity"]))
    recent_global = history.loc[history["date"] > cutoff - pd.Timedelta(days=28)].groupby("material_code", as_index=False)["amount"].sum()
    recent_global["log_amount"] = np.log1p(recent_global["amount"])
    recent_global["popularity"] = recent_global["log_amount"] / max(float(recent_global["log_amount"].max()), 1e-9)
    recent_global = recent_global.sort_values(["popularity", "material_code"], ascending=[False, True])
    global_recent_top = recent_global["material_code"].tolist()
    global_recent_popularity = dict(zip(recent_global["material_code"], recent_global["popularity"]))
    return Snapshot(
        pairs=pairs,
        customer_county=customer_county,
        customer_sku_count=customer_sku_count,
        customer_active_days=customer_active_days,
        county_customer_count=county_customer_count,
        county_top=county_top,
        county_popularity=county_popularity,
        global_top=global_top,
        global_popularity=global_popularity,
        global_recent_top=global_recent_top,
        global_recent_popularity=global_recent_popularity,
    )


def _normalize_within_customer(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = frame[column].to_numpy(dtype=float)
    maximum = frame.groupby("customer_id")[column].transform("max").to_numpy(dtype=float)
    return np.divide(values, maximum, out=np.zeros_like(values), where=maximum > 0)


def _fallback_score(snapshot: Snapshot, county: str, sku: str, params: ModelParams) -> float:
    county_count = snapshot.county_customer_count.get(county, 0)
    reliability = county_count / (county_count + params.county_smoothing) if params.county_smoothing > 0 else 1.0
    county_score = snapshot.county_popularity.get(county, {}).get(sku, 0.0)
    global_score = snapshot.global_popularity.get(sku, 0.0)
    recent_score = snapshot.global_recent_popularity.get(sku, 0.0)
    global_mix = (1.0 - params.cold_recent_weight) * global_score + params.cold_recent_weight * recent_score
    return reliability * county_score + (1.0 - reliability) * global_mix


def _complete_with_fallback(snapshot: Snapshot, customer: str, personal: list[tuple[str, float]], params: ModelParams, k: int) -> list[str]:
    county = snapshot.customer_county.get(customer, "<unknown>")
    candidate_scores = {sku: score for sku, score in personal}
    fallback_skus = (
        snapshot.county_top.get(county, [])[:FALLBACK_POOL]
        + snapshot.global_top[:FALLBACK_POOL]
        + snapshot.global_recent_top[:FALLBACK_POOL]
    )
    for sku in fallback_skus:
        fallback = params.fallback_weight * _fallback_score(snapshot, county, sku, params)
        candidate_scores[sku] = candidate_scores.get(sku, 0.0) + fallback
    ordered = sorted(candidate_scores, key=lambda sku: (-candidate_scores[sku], sku))
    if len(ordered) < k:
        raise ValueError(f"Could not produce {k} SKUs for {customer}")
    return ordered[:k]


def recommend(snapshot: Snapshot, targets: pd.DataFrame, params: ModelParams) -> dict[tuple[str, str], list[str]]:
    """Return fixed-K recommendations for customer/date target rows."""
    if params.decay_days <= 0 or params.k <= 0 or params.cold_start_k <= 0 or params.county_smoothing < 0:
        raise ValueError("Invalid model parameters")
    if not 0 <= params.personal_slots <= params.k or not 0 <= params.cold_recent_weight <= 1:
        raise ValueError("Invalid model parameters")
    targets = targets[["customer_id", "target_date"]].copy()
    targets["customer_id"] = targets["customer_id"].astype(str)
    targets["target_date"] = pd.to_datetime(targets["target_date"])
    answers: dict[tuple[str, str], list[str]] = {}
    for target_date, requested in targets.groupby("target_date", sort=False):
        customers = requested["customer_id"].drop_duplicates().tolist()
        frame = snapshot.pairs.loc[snapshot.pairs["customer_id"].isin(customers)].copy()
        top_by_customer: dict[str, list[tuple[str, float]]] = {}
        if not frame.empty:
            age = (target_date - frame["last_order_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
            frame["repeat_signal"] = np.log1p(frame["total_qty"].to_numpy(dtype=float)) * np.exp(-age / params.decay_days)
            intervals = frame["median_interval_days"].to_numpy(dtype=float)
            frame["cycle_signal"] = 0.0
            valid_cycle = intervals > 0
            frame.loc[valid_cycle, "cycle_signal"] = np.exp(-np.abs(age[valid_cycle] - intervals[valid_cycle]) / np.maximum(intervals[valid_cycle], 7.0))
            frame["trend_signal"] = np.divide(frame["qty_28d"].to_numpy(dtype=float), np.maximum(frame["qty_56d"].to_numpy(dtype=float), 1.0))
            frame["county_signal"] = np.log1p(frame["county_qty"].to_numpy(dtype=float))
            frame["score"] = (
                _normalize_within_customer(frame, "repeat_signal")
                + params.cycle_weight * frame["cycle_signal"].to_numpy(dtype=float)
                + params.trend_weight * frame["trend_signal"].to_numpy(dtype=float)
                + params.county_weight * _normalize_within_customer(frame, "county_signal")
            )
            ranked = frame.sort_values(["customer_id", "score", "last_order_date", "material_code"], ascending=[True, False, False, True])
            for customer, group in ranked.groupby("customer_id", sort=False):
                active_days = snapshot.customer_active_days.get(str(customer), 0)
                limit = FALLBACK_POOL if active_days <= params.low_activity_day_threshold else params.k
                top_by_customer[str(customer)] = list(zip(group["material_code"].head(limit), group["score"].head(limit)))

        for customer in customers:
            personal = top_by_customer.get(customer, [])
            active_days = snapshot.customer_active_days.get(customer, 0)
            if active_days == 0:
                selected = _complete_with_fallback(snapshot, customer, [], params, params.cold_start_k)
            elif active_days <= params.low_activity_day_threshold:
                selected = _complete_with_fallback(snapshot, customer, personal[:params.personal_slots], params, params.k)
            else:
                selected = [sku for sku, _ in personal[:params.k]]
                if len(selected) < params.k:
                    selected = _complete_with_fallback(snapshot, customer, personal, params, params.k)
            answers[(customer, target_date.strftime("%Y%m%d"))] = selected
    return answers


def macro_f1(predictions: dict[tuple[str, str], list[str]], actual: dict[tuple[str, str], set[str]]) -> float:
    """Match sample-F1 -> store-average -> equal-weight store-average scoring."""
    rows: list[tuple[str, float]] = []
    for (customer, date), truth in actual.items():
        predicted = set(predictions.get((customer, date), []))
        hits = len(predicted & truth)
        precision = hits / len(predicted) if predicted else 0.0
        recall = hits / len(truth) if truth else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((customer, f1))
    return float(pd.DataFrame(rows, columns=["customer_id", "f1"]).groupby("customer_id")["f1"].mean().mean()) if rows else 0.0
