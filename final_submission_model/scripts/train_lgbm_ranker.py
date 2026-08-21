"""Historical-only M->M+2 validation for the far-horizon LightGBM ranker.

This script never reads the embedded Nov-Dec answer and never writes a December
submission. It compares LightGBM with the frozen rule baseline on identical
historical customer-date groups using the official store-macro F1 aggregation.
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
from scipy.sparse import csr_matrix

from backtest_data import build_daily_evaluation
from time_decay_model import ModelParams, build_snapshot, load_customer_counties, load_daily_orders, macro_f1, recommend


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
TRAIN_CUTOFFS = pd.to_datetime(["2025-04-30", "2025-05-31", "2025-06-30"])
VALID_CUTOFFS = pd.to_datetime(["2025-07-31", "2025-08-31"])
K_HISTORY = 8
K_COLD_START = 5
PERSONAL_POOL = 12
POPULAR_POOL = 12
ASSOCIATION_POOL = 10
ASSOCIATION_UNIVERSE = 800
NEGATIVES_PER_GROUP = 16
TRAIN_SAMPLE_MODULO = 3
RULE_PARAMS_PATH = ROOT / "config" / "daily_rule_best.json"

FEATURES = [
    "personal_score", "log_total_qty", "age_days", "pair_active_days",
    "cycle_score", "qty_28d", "qty_56d", "trend_ratio", "county_popularity",
    "global_popularity", "recent_global_popularity", "association_score",
    "in_last_basket", "target_dow", "target_day", "days_ahead",
]


@dataclass
class Context:
    cutoff: pd.Timestamp
    snapshot: object
    pairs: dict[str, pd.DataFrame]
    last_basket: dict[str, np.ndarray]
    association: np.ndarray
    sku_index: dict[str, int]


def parse_dates(value: str) -> pd.DatetimeIndex:
    dates = pd.to_datetime([part.strip() for part in value.split(",") if part.strip()])
    if not len(dates) or dates.isna().any() or not dates.is_month_end.all():
        raise ValueError("cutoffs must be comma-separated month-end dates, for example 2025-04-30")
    return dates


def load_rule_params(path: Path) -> ModelParams:
    """Load the frozen daily M->M+2 rule baseline without silently changing it."""
    if not path.is_file():
        raise FileNotFoundError(f"frozen rule baseline is missing: {path}")
    best = json.loads(path.read_text(encoding="utf-8")).get("best")
    if not isinstance(best, dict):
        raise ValueError(f"invalid frozen rule baseline: {path}")
    return ModelParams(
        decay_days=float(best["decay_days"]), cycle_weight=float(best["cycle_weight"]),
        trend_weight=float(best["trend_weight"]), county_weight=float(best["county_weight"]),
        k=int(best["k"]), cold_start_k=int(best["cold_start_k"]),
        cold_recent_weight=float(best["cold_recent_weight"]),
        low_activity_day_threshold=int(best["low_activity_day_threshold"]),
        personal_slots=int(best["personal_slots"]), fallback_weight=float(best["fallback_weight"]),
        county_smoothing=float(best["county_smoothing"]),
    )


def _sample_key(customer: str, date: pd.Timestamp) -> bool:
    digest = hashlib.blake2b(f"{customer}|{date:%Y%m%d}".encode(), digest_size=4).digest()
    return int.from_bytes(digest, "little") % TRAIN_SAMPLE_MODULO == 0


def build_context(daily: pd.DataFrame, counties: dict[str, str], cutoff: pd.Timestamp) -> Context:
    print(f"  Building snapshot for {cutoff.date()}...", flush=True)
    snapshot = build_snapshot(daily, counties, cutoff)
    history = daily.loc[daily["date"] <= cutoff].copy()
    pair_days = history.groupby(["customer_id", "material_code"])["date"].nunique().rename("pair_active_days")
    pairs = snapshot.pairs.reset_index(drop=True).merge(pair_days, on=["customer_id", "material_code"], how="left")
    # Keep material_code as a normal column: it is sorted repeatedly while
    # constructing each daily candidate set, so an identical index level would
    # make pandas treat the sort key as ambiguous.
    pair_lookup = {str(customer): frame.reset_index(drop=True) for customer, frame in pairs.groupby("customer_id", sort=False)}

    # Co-occurrence is deliberately restricted to a high-frequency universe.
    # A dense all-SKU matrix is O(number_of_skus^2) and can exhaust memory;
    # association is only a supplemental candidate source, while personal and
    # county/global pools still retain their full original coverage.
    sku_codes = snapshot.global_top[:ASSOCIATION_UNIVERSE]
    sku_index = {sku: idx for idx, sku in enumerate(sku_codes)}
    baskets = history.groupby(["customer_id", "date"], sort=False)["material_code"].agg(lambda x: list(set(x.astype(str))))
    transaction_codes = baskets.tolist()
    row_ids: list[int] = []
    col_ids: list[int] = []
    for row_id, basket in enumerate(transaction_codes):
        for sku in basket:
            idx = sku_index.get(sku)
            if idx is not None:
                row_ids.append(row_id)
                col_ids.append(idx)
    print(f"  Building association matrix: {len(transaction_codes):,} baskets x {len(sku_codes):,} SKUs...", flush=True)
    matrix = csr_matrix((np.ones(len(row_ids), dtype=np.float32), (row_ids, col_ids)), shape=(len(transaction_codes), len(sku_codes)))
    cooccurrence = (matrix.T @ matrix).toarray().astype(np.float32)
    diagonal = np.maximum(np.diag(cooccurrence), 1.0)
    association = cooccurrence / diagonal[:, None]
    np.fill_diagonal(association, 0.0)
    last = history.sort_values(["customer_id", "date"]).groupby("customer_id", sort=False).tail(1).groupby("customer_id")["material_code"].agg(list)
    last_basket = {str(customer): np.asarray([sku_index[sku] for sku in skus if sku in sku_index], dtype=int) for customer, skus in last.items()}
    return Context(cutoff=cutoff, snapshot=snapshot, pairs=pair_lookup, last_basket=last_basket, association=association, sku_index=sku_index)


def candidate_rows(context: Context, customer: str, target_date: pd.Timestamp) -> tuple[list[dict[str, float]], list[str]]:
    snapshot = context.snapshot
    county = snapshot.customer_county.get(customer, "<unknown>")
    pair = context.pairs.get(customer)
    personal: dict[str, dict[str, float]] = {}
    if pair is not None and not pair.empty:
        frame = pair.copy()
        age = (target_date - frame["last_order_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
        repeat = np.log1p(frame["total_qty"].to_numpy(dtype=float)) * np.exp(-age / 60.0)
        frame["personal_score"] = repeat / max(float(repeat.max()), 1e-9)
        intervals = frame["median_interval_days"].to_numpy(dtype=float)
        cycle = np.zeros(len(frame), dtype=float)
        valid = intervals > 0
        cycle[valid] = np.exp(-np.abs(age[valid] - intervals[valid]) / np.maximum(intervals[valid], 7.0))
        frame["age_days"] = age
        frame["cycle_score"] = cycle
        frame["trend_ratio"] = frame["qty_28d"].to_numpy(dtype=float) / np.maximum(frame["qty_56d"].to_numpy(dtype=float), 1.0)
        frame = frame.sort_values(["personal_score", "last_order_date", "material_code"], ascending=[False, False, True])
        for row in frame.head(PERSONAL_POOL).itertuples(index=False):
            personal[str(row.material_code)] = {
                "personal_score": float(row.personal_score), "log_total_qty": float(np.log1p(row.total_qty)),
                "age_days": float(row.age_days), "pair_active_days": float(row.pair_active_days),
                "cycle_score": float(row.cycle_score), "qty_28d": float(row.qty_28d),
                "qty_56d": float(row.qty_56d), "trend_ratio": float(row.trend_ratio),
            }

    last_indices = context.last_basket.get(customer, np.array([], dtype=int))
    last_index_set = set(last_indices.tolist())
    association_vector = context.association[last_indices].max(axis=0) if len(last_indices) else np.zeros(len(context.sku_index), dtype=float)
    association_candidates = [snapshot.global_top[idx] for idx in np.argsort(-association_vector)[:ASSOCIATION_POOL] if association_vector[idx] > 0]
    candidates = list(personal) + snapshot.county_top.get(county, [])[:POPULAR_POOL] + snapshot.global_top[:POPULAR_POOL] + snapshot.global_recent_top[:POPULAR_POOL] + association_candidates
    unique_candidates = list(dict.fromkeys(candidates))
    rows: list[dict[str, float]] = []
    for sku in unique_candidates:
        idx = context.sku_index.get(sku)
        personal_values = personal.get(sku, {})
        row = {feature: 0.0 for feature in FEATURES}
        row.update(personal_values)
        row["county_popularity"] = float(snapshot.county_popularity.get(county, {}).get(sku, 0.0))
        row["global_popularity"] = float(snapshot.global_popularity.get(sku, 0.0))
        row["recent_global_popularity"] = float(snapshot.global_recent_popularity.get(sku, 0.0))
        row["association_score"] = float(association_vector[idx]) if idx is not None else 0.0
        row["in_last_basket"] = float(idx in last_index_set) if idx is not None else 0.0
        row["target_dow"] = float(target_date.dayofweek)
        row["target_day"] = float(target_date.day)
        row["days_ahead"] = float((target_date - context.cutoff).days)
        rows.append(row)
    return rows, unique_candidates


def make_dataset(context: Context, targets: pd.DataFrame, actual: dict[tuple[str, str], set[str]], training: bool) -> tuple[pd.DataFrame, np.ndarray, list[int], float]:
    frames: list[pd.DataFrame] = []
    labels: list[int] = []
    groups: list[int] = []
    candidate_hits = 0
    candidate_total = 0
    for row in targets.itertuples(index=False):
        customer = str(row.customer_id)
        target_date = pd.Timestamp(row.target_date)
        if training and not _sample_key(customer, target_date):
            continue
        truth = actual[(customer, target_date.strftime("%Y%m%d"))]
        feature_rows, candidates = candidate_rows(context, customer, target_date)
        candidate_hits += len(set(candidates) & truth)
        candidate_total += len(truth)
        target = np.asarray([int(sku in truth) for sku in candidates], dtype=np.int8)
        if training:
            positives = np.flatnonzero(target)
            # Pick difficult negatives by the frozen-rule signals, rather than by
            # candidate-source insertion order (personal -> county -> global).
            negative_scores = np.asarray([
                row["personal_score"] + 0.10 * row["county_popularity"]
                + 0.10 * row["global_popularity"] + 0.05 * row["recent_global_popularity"]
                + 0.05 * row["association_score"]
                for row in feature_rows
            ])
            negatives = np.flatnonzero(target == 0)
            negatives = negatives[np.argsort(-negative_scores[negatives], kind="stable")[:NEGATIVES_PER_GROUP]]
            selected = np.sort(np.concatenate([positives, negatives]))
            if not len(positives):
                continue
            feature_rows = [feature_rows[index] for index in selected]
            target = target[selected]
        frames.append(pd.DataFrame(feature_rows, columns=FEATURES))
        labels.extend(target.tolist())
        groups.append(len(target))
    if not frames:
        raise ValueError("No usable ranking groups were generated")
    return pd.concat(frames, ignore_index=True), np.asarray(labels, dtype=np.int8), groups, candidate_hits / candidate_total if candidate_total else 0.0


def candidate_recall(context: Context, targets: pd.DataFrame, actual: dict[tuple[str, str], set[str]]) -> float:
    """Measure the upper bound imposed by the LightGBM candidate pool."""
    hits = 0
    total = 0
    for row in targets.itertuples(index=False):
        customer = str(row.customer_id)
        date = pd.Timestamp(row.target_date)
        truth = actual[(customer, date.strftime("%Y%m%d"))]
        _, candidates = candidate_rows(context, customer, date)
        hits += len(set(candidates) & truth)
        total += len(truth)
    return hits / total if total else 0.0


def predict_groups(model: lgb.LGBMRanker, features: pd.DataFrame, groups: list[int], targets: pd.DataFrame, candidate_sets: list[list[str]], context: Context) -> dict[tuple[str, str], list[str]]:
    scores = model.predict(features[FEATURES])
    predictions: dict[tuple[str, str], list[str]] = {}
    offset = 0
    for group_size, target, candidates in zip(groups, targets.itertuples(index=False), candidate_sets):
        group_scores = scores[offset:offset + group_size]
        offset += group_size
        customer = str(target.customer_id)
        k = K_COLD_START if context.snapshot.customer_active_days.get(customer, 0) == 0 else K_HISTORY
        ordered = [candidates[index] for index in np.argsort(-group_scores)]
        predictions[(customer, pd.Timestamp(target.target_date).strftime("%Y%m%d"))] = ordered[:k]
    return predictions


def make_prediction_features(context: Context, targets: pd.DataFrame) -> tuple[pd.DataFrame, list[int], list[list[str]]]:
    frames: list[pd.DataFrame] = []
    groups: list[int] = []
    candidates_by_group: list[list[str]] = []
    for row in targets.itertuples(index=False):
        feature_rows, candidates = candidate_rows(context, str(row.customer_id), pd.Timestamp(row.target_date))
        frames.append(pd.DataFrame(feature_rows, columns=FEATURES))
        groups.append(len(candidates))
        candidates_by_group.append(candidates)
    return pd.concat(frames, ignore_index=True), groups, candidates_by_group


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a far-horizon LightGBM ranker on historical M->M+2 windows only.")
    parser.add_argument(
        "--source-cutoffs", default="2025-04-30,2025-05-31,2025-06-30,2025-07-31,2025-08-31",
        help="All candidate history cutoffs. A source enters training only after its M+2 labels are observable.",
    )
    parser.add_argument("--valid-cutoffs", default=",".join(date.strftime("%Y-%m-%d") for date in VALID_CUTOFFS))
    parser.add_argument("--rule-params", type=Path, default=RULE_PARAMS_PATH)
    parser.add_argument(
        "--recency-half-life-months", type=float, default=2.0,
        help="Exponential sample-weight half-life in months measured from label month to validation cutoff.",
    )
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=40)
    parser.add_argument("--threads", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--prefix", default="lgbm_far_horizon_validation")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_cutoffs = parse_dates(args.source_cutoffs).sort_values()
    valid_cutoffs = parse_dates(args.valid_cutoffs).sort_values()
    if args.recency_half_life_months <= 0:
        raise ValueError("--recency-half-life-months must be positive")
    rule_params = load_rule_params(args.rule_params)
    OUTPUT_DIR.mkdir(exist_ok=True)
    daily = load_daily_orders()
    counties = load_customer_counties()

    validation_rows: list[dict[str, object]] = []
    source_cache: dict[pd.Timestamp, tuple[pd.DataFrame, np.ndarray, list[int], float, pd.Period]] = {}
    for cutoff in valid_cutoffs:
        # A source cutoff M produces labels in M+2. Those labels may be used only
        # after their target month has ended at this validation cutoff.
        eligible = [source for source in source_cutoffs if source + pd.offsets.MonthEnd(2) <= cutoff]
        if not eligible:
            raise ValueError(f"no completed M+2 training labels are available by validation cutoff {cutoff.date()}")
        train_frames: list[pd.DataFrame] = []
        train_labels: list[np.ndarray] = []
        train_weights: list[np.ndarray] = []
        train_groups: list[int] = []
        train_diagnostics: list[dict[str, object]] = []
        for source in eligible:
            if source not in source_cache:
                print(f"Preparing eligible train period {source.date()}...", flush=True)
                targets, actual, month = build_daily_evaluation(daily, source)
                source_cache[source] = (*make_dataset(build_context(daily, counties, source), targets, actual, training=True), month)
            features, labels, groups, recall, label_month = source_cache[source]
            age_months = (cutoff.year - label_month.year) * 12 + cutoff.month - label_month.month
            weight = float(np.exp(-age_months / args.recency_half_life_months))
            train_frames.append(features)
            train_labels.append(labels)
            train_weights.append(np.full(len(labels), weight, dtype=np.float32))
            train_groups.extend(groups)
            train_diagnostics.append({
                "source_cutoff": source.strftime("%Y-%m-%d"), "label_month": str(label_month),
                "sampled_groups": len(groups), "candidate_recall": recall, "age_months": age_months, "sample_weight": weight,
            })
        train_x = pd.concat(train_frames, ignore_index=True)
        train_y = np.concatenate(train_labels)
        print(f"Fitting {cutoff.date()} validation model on {len(train_groups):,} groups / {len(train_x):,} rows from {len(eligible)} completed label windows...", flush=True)
        model = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", learning_rate=0.05, n_estimators=args.n_estimators,
            num_leaves=args.num_leaves, min_child_samples=args.min_child_samples, subsample=0.8,
            colsample_bytree=0.9, reg_lambda=1.0, n_jobs=args.threads, random_state=args.seed, verbosity=-1,
        )
        model.fit(train_x[FEATURES], train_y, group=train_groups, sample_weight=np.concatenate(train_weights))

        print(f"Preparing validation period {cutoff.date()}...", flush=True)
        targets, actual, month = build_daily_evaluation(daily, cutoff)
        context = build_context(daily, counties, cutoff)
        features, groups, candidates = make_prediction_features(context, targets)
        model_predictions = predict_groups(model, features, groups, targets, candidates, context)
        rule_predictions = recommend(context.snapshot, targets, rule_params)
        model_score = macro_f1(model_predictions, actual)
        rule_score = macro_f1(rule_predictions, actual)
        recall = candidate_recall(context, targets, actual)
        result = {
            "cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": str(month),
            "daily_samples": len(targets), "stores": int(targets["customer_id"].nunique()),
            "candidate_recall": recall, "rule_macro_f1": rule_score, "lgbm_macro_f1": model_score,
            "lgbm_minus_rule": model_score - rule_score,
            "training_windows": "|".join(item["source_cutoff"] for item in train_diagnostics),
            "training_rows": len(train_x), "training_groups": len(train_groups),
            "training_detail": json.dumps(train_diagnostics, ensure_ascii=False),
        }
        validation_rows.append(result)
        print(
            f"Validate {cutoff.date()} -> {month}: candidate_recall={recall:.4f}, "
            f"rule_f1={rule_score:.6f}, lgbm_f1={model_score:.6f}, delta={model_score - rule_score:+.6f}", flush=True
        )

    validation = pd.DataFrame(validation_rows)
    csv_path = OUTPUT_DIR / f"{args.prefix}.csv"
    validation.to_csv(csv_path, index=False, encoding="utf-8-sig")
    report = {
        "protocol": "historical M->M+2 daily labels; sample F1 -> customer mean -> macro customer mean",
        "data_boundary": "Jan-Oct orders only; no embedded Nov-Dec answer and no December inference",
        "source_cutoffs": [date.strftime("%Y-%m-%d") for date in source_cutoffs],
        "validation_cutoffs": [date.strftime("%Y-%m-%d") for date in valid_cutoffs],
        "training_policy": "for each validation cutoff, train only on M+2 labels whose target month has ended; each label window receives exp(-age_months / half_life_months) sample weight",
        "recency_half_life_months": args.recency_half_life_months,
        "frozen_rule_params": rule_params.__dict__, "features": FEATURES,
        "lightgbm": {"n_estimators": args.n_estimators, "num_leaves": args.num_leaves, "min_child_samples": args.min_child_samples, "threads": args.threads, "seed": args.seed},
        "validation": validation_rows,
        "equal_cutoff_means": {
            "candidate_recall": float(validation["candidate_recall"].mean()),
            "rule_macro_f1": float(validation["rule_macro_f1"].mean()),
            "lgbm_macro_f1": float(validation["lgbm_macro_f1"].mean()),
            "lgbm_minus_rule": float(validation["lgbm_minus_rule"].mean()),
        },
        "output": str(csv_path.relative_to(ROOT)),
        "next_step": "Promote LightGBM only if it exceeds the frozen rule baseline on most validation cutoffs and has adequate candidate recall.",
    }
    report_path = OUTPUT_DIR / f"{args.prefix}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nEqual-cutoff historical validation means:")
    print(validation[["candidate_recall", "rule_macro_f1", "lgbm_macro_f1", "lgbm_minus_rule"]].mean().to_string())
    print(f"CSV report: {csv_path}")
    print(f"JSON report: {report_path}")
    return 0


if __name__ == "__main__":
    main()
