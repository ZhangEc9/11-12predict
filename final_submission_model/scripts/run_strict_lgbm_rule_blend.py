"""Strict far-horizon validation and rank-score blend for December.

The script uses only historical M->M+2 labels.  It first validates the
frozen rule, LightGBM, and several within-group rank-score blends for the
2025-09 and 2025-10 target months.  A December blend is produced only when
one rule weight beats pure LightGBM on *both* historical windows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from backtest_data import build_daily_evaluation
from time_decay_model import ModelParams, load_customer_counties, load_daily_orders, macro_f1, recommend
from train_lgbm_ranker import (
    FEATURES,
    K_COLD_START,
    K_HISTORY,
    build_context,
    candidate_recall,
    load_rule_params,
    make_dataset,
    make_prediction_features,
    parse_dates,
    predict_groups,
)
from data_paths import SUBMISSION_TEMPLATE_PATH


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
TEMPLATE_PATH = SUBMISSION_TEMPLATE_PATH
FORECAST_CUTOFF = pd.Timestamp("2025-10-31")
DEFAULT_SOURCES = "2025-04-30,2025-05-31,2025-06-30,2025-07-31,2025-08-31"
DEFAULT_VALID = "2025-07-31,2025-08-31"
DEFAULT_RULE_WEIGHTS = "0.1,0.2,0.3,0.4,0.5"
DEFAULT_BASELINE_REPORT = OUTPUT_DIR / "lgbm_rolling_recency_v1.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict M->M+2 LightGBM/rule rank blend. December is written only after two-window promotion."
    )
    parser.add_argument("--source-cutoffs", default=DEFAULT_SOURCES)
    parser.add_argument("--valid-cutoffs", default=DEFAULT_VALID)
    parser.add_argument("--rule-weights", default=DEFAULT_RULE_WEIGHTS, help="Rule rank weights in [0, 1], comma-separated.")
    parser.add_argument("--rule-params", type=Path, default=ROOT / "config" / "daily_rule_best.json")
    parser.add_argument(
        "--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT,
        help="Existing frozen strict rule/LightGBM report. Reused by default to avoid duplicate scoring.",
    )
    parser.add_argument(
        "--recompute-baselines", action="store_true",
        help="Recalculate rule/LightGBM F1 instead of reusing --baseline-report. Normally unnecessary.",
    )
    parser.add_argument("--recency-half-life-months", type=float, default=2.0)
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=40)
    parser.add_argument("--threads", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--prefix", default="strict_lgbm_rule_rank_blend")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "submission_december_lgbm_rule_rank_blend.csv",
        help="December-only output, created only if a blend passes both historical windows.",
    )
    return parser.parse_args()


def parse_weights(value: str) -> list[float]:
    weights = sorted(set(float(part.strip()) for part in value.split(",") if part.strip()))
    if not weights or any(weight <= 0 or weight >= 1 for weight in weights):
        raise ValueError("--rule-weights must contain values strictly between 0 and 1")
    return weights


def load_cached_baselines(path: Path, cutoffs: pd.DatetimeIndex) -> dict[str, dict[str, object]]:
    """Read the already-frozen strict baseline metrics, with cutoff checks."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Frozen baseline report not found: {path}. Use --recompute-baselines only if that report is unavailable."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = payload.get("validation")
    if not isinstance(entries, list):
        raise ValueError(f"invalid frozen baseline report: {path}")
    by_cutoff = {str(item.get("cutoff")): item for item in entries if isinstance(item, dict)}
    required = [date.strftime("%Y-%m-%d") for date in cutoffs]
    missing = [cutoff for cutoff in required if cutoff not in by_cutoff]
    if missing:
        raise ValueError(f"frozen baseline report does not contain strict cutoffs: {', '.join(missing)}")
    for cutoff in required:
        entry = by_cutoff[cutoff]
        absent = [name for name in ("candidate_recall", "rule_macro_f1", "lgbm_macro_f1") if name not in entry]
        if absent:
            raise ValueError(f"frozen baseline report entry {cutoff} is missing: {', '.join(absent)}")
    return {cutoff: by_cutoff[cutoff] for cutoff in required}


def fit_ranker(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: list[int],
    sample_weights: np.ndarray,
    args: argparse.Namespace,
) -> lgb.LGBMRanker:
    model = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", learning_rate=0.05,
        n_estimators=args.n_estimators, num_leaves=args.num_leaves,
        min_child_samples=args.min_child_samples, subsample=0.8,
        colsample_bytree=0.9, reg_lambda=1.0, n_jobs=args.threads,
        random_state=args.seed, verbosity=-1,
    )
    model.fit(features[FEATURES], labels, group=groups, sample_weight=sample_weights)
    return model


def rank_score(values: np.ndarray) -> np.ndarray:
    """Map a model's values to [0, 1] within one customer-date candidate group.

    Average ranks deliberately keep ties equal.  This prevents arbitrary SKU
    code ordering from becoming a synthetic rule preference for candidates
    that receive the same rule score.
    """
    if len(values) == 0:
        return values
    if len(values) == 1:
        return np.ones(1, dtype=float)
    ranks = pd.Series(values).rank(method="average", ascending=False).to_numpy(dtype=float)
    return 1.0 - (ranks - 1.0) / (len(values) - 1.0)


def _fallback_score(snapshot: object, county: str, sku: str, params: ModelParams) -> float:
    county_count = snapshot.county_customer_count.get(county, 0)
    reliability = county_count / (county_count + params.county_smoothing) if params.county_smoothing > 0 else 1.0
    county_score = snapshot.county_popularity.get(county, {}).get(sku, 0.0)
    global_score = snapshot.global_popularity.get(sku, 0.0)
    recent_score = snapshot.global_recent_popularity.get(sku, 0.0)
    global_mix = (1.0 - params.cold_recent_weight) * global_score + params.cold_recent_weight * recent_score
    return float(reliability * county_score + (1.0 - reliability) * global_mix)


def rule_candidate_scores(context: object, customer: str, target_date: pd.Timestamp, candidates: list[str], params: ModelParams) -> np.ndarray:
    """Score the LightGBM candidate pool with the frozen rule's own signals.

    The fallback and low-activity branches mirror ``time_decay_model.recommend``.
    The blend therefore changes only the ranking combination, not the rule
    baseline's calibrated treatment of sparse customers.
    """
    snapshot = context.snapshot
    county = snapshot.customer_county.get(customer, "<unknown>")
    pair = context.pairs.get(customer)
    personal_scores: dict[str, float] = {}
    ranked_personal: list[str] = []
    if pair is not None and not pair.empty:
        frame = pair.copy()
        age = (target_date - frame["last_order_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
        repeat = np.log1p(frame["total_qty"].to_numpy(dtype=float)) * np.exp(-age / params.decay_days)
        maximum = max(float(repeat.max()), 1e-9)
        frame["rule_score"] = repeat / maximum
        intervals = frame["median_interval_days"].to_numpy(dtype=float)
        cycle = np.zeros(len(frame), dtype=float)
        valid_cycle = intervals > 0
        cycle[valid_cycle] = np.exp(-np.abs(age[valid_cycle] - intervals[valid_cycle]) / np.maximum(intervals[valid_cycle], 7.0))
        trend = frame["qty_28d"].to_numpy(dtype=float) / np.maximum(frame["qty_56d"].to_numpy(dtype=float), 1.0)
        county_signal = np.log1p(frame["county_qty"].to_numpy(dtype=float))
        county_max = max(float(county_signal.max()), 1e-9)
        frame["rule_score"] += (
            params.cycle_weight * cycle
            + params.trend_weight * trend
            + params.county_weight * county_signal / county_max
        )
        frame = frame.sort_values(["rule_score", "last_order_date", "material_code"], ascending=[False, False, True])
        personal_scores = dict(zip(frame["material_code"].astype(str), frame["rule_score"].astype(float)))
        ranked_personal = frame["material_code"].astype(str).tolist()

    active_days = snapshot.customer_active_days.get(customer, 0)
    if active_days == 0:
        retained_personal: set[str] = set()
        use_fallback = True
    elif active_days <= params.low_activity_day_threshold:
        retained_personal = set(ranked_personal[:params.personal_slots])
        use_fallback = True
    else:
        retained_personal = set(ranked_personal)
        use_fallback = len(ranked_personal) < params.k

    scores = np.asarray(
        [personal_scores.get(sku, 0.0) if sku in retained_personal else 0.0 for sku in candidates], dtype=float
    )
    if use_fallback:
        scores += np.asarray(
            [params.fallback_weight * _fallback_score(snapshot, county, sku, params) for sku in candidates], dtype=float
        )
    return scores


def raw_lgbm_scores(
    model: lgb.LGBMRanker,
    features: pd.DataFrame,
    groups: list[int],
) -> list[np.ndarray]:
    raw = model.predict(features[FEATURES])
    result: list[np.ndarray] = []
    offset = 0
    for size in groups:
        result.append(raw[offset:offset + size])
        offset += size
    if offset != len(raw):
        raise ValueError("prediction group sizes do not match LightGBM score rows")
    return result


def blend_predictions(
    lgbm_rank_scores: list[np.ndarray],
    rule_rank_scores: list[np.ndarray],
    candidates_by_group: list[list[str]],
    targets: pd.DataFrame,
    context: object,
    rule_weight: float,
) -> dict[tuple[str, str], list[str]]:
    predictions: dict[tuple[str, str], list[str]] = {}
    for lgbm_values, rule_values, candidates, target in zip(
        lgbm_rank_scores, rule_rank_scores, candidates_by_group, targets.itertuples(index=False)
    ):
        customer = str(target.customer_id)
        date = pd.Timestamp(target.target_date)
        combined = (1.0 - rule_weight) * lgbm_values + rule_weight * rule_values
        # Code is only a deterministic final tiebreaker; tied score values keep
        # the same rank contribution above.
        order = sorted(range(len(candidates)), key=lambda index: (-combined[index], candidates[index]))
        k = K_COLD_START if context.snapshot.customer_active_days.get(customer, 0) == 0 else K_HISTORY
        predictions[(customer, date.strftime("%Y%m%d"))] = [candidates[index] for index in order[:k]]
    return predictions


def collect_training(
    daily: pd.DataFrame,
    counties: dict[str, str],
    source_cutoffs: pd.DatetimeIndex,
    available_at: pd.Timestamp,
    half_life_months: float,
    cache: dict[pd.Timestamp, tuple[pd.DataFrame, np.ndarray, list[int], float, pd.Period]],
) -> tuple[pd.DataFrame, np.ndarray, list[int], np.ndarray, list[dict[str, object]]]:
    eligible = [source for source in source_cutoffs if source + pd.offsets.MonthEnd(2) <= available_at]
    if not eligible:
        raise ValueError(f"no completed M->M+2 labels available at {available_at.date()}")
    frames: list[pd.DataFrame] = []
    labels: list[np.ndarray] = []
    group_sizes: list[int] = []
    weights: list[np.ndarray] = []
    detail: list[dict[str, object]] = []
    for source in eligible:
        if source not in cache:
            print(f"Preparing completed training window {source.date()}...", flush=True)
            targets, actual, label_month = build_daily_evaluation(daily, source)
            cache[source] = (*make_dataset(build_context(daily, counties, source), targets, actual, training=True), label_month)
        features, label, groups, recall, label_month = cache[source]
        age_months = (available_at.year - label_month.year) * 12 + available_at.month - label_month.month
        weight = float(np.exp(-age_months / half_life_months))
        frames.append(features)
        labels.append(label)
        group_sizes.extend(groups)
        weights.append(np.full(len(label), weight, dtype=np.float32))
        detail.append({
            "source_cutoff": source.strftime("%Y-%m-%d"), "label_month": str(label_month),
            "sampled_groups": len(groups), "candidate_recall": recall,
            "age_months": age_months, "sample_weight": weight,
        })
    return pd.concat(frames, ignore_index=True), np.concatenate(labels), group_sizes, np.concatenate(weights), detail


def main() -> int:
    args = parse_args()
    if args.recency_half_life_months <= 0:
        raise ValueError("--recency-half-life-months must be positive")
    source_cutoffs = parse_dates(args.source_cutoffs).sort_values()
    valid_cutoffs = parse_dates(args.valid_cutoffs).sort_values()
    if [date.strftime("%Y-%m") for date in valid_cutoffs] != ["2025-07", "2025-08"]:
        raise ValueError("strict promotion is intentionally fixed to 2025-07-31 and 2025-08-31 cutoffs (September and October labels)")
    rule_weights = parse_weights(args.rule_weights)
    params = load_rule_params(args.rule_params)
    baseline_cache = None if args.recompute_baselines else load_cached_baselines(args.baseline_report, valid_cutoffs)
    OUTPUT_DIR.mkdir(exist_ok=True)
    daily = load_daily_orders()
    counties = load_customer_counties()
    cache: dict[pd.Timestamp, tuple[pd.DataFrame, np.ndarray, list[int], float, pd.Period]] = {}
    rows: list[dict[str, object]] = []

    for cutoff in valid_cutoffs:
        train_x, train_y, train_groups, train_weights, training_detail = collect_training(
            daily, counties, source_cutoffs, cutoff, args.recency_half_life_months, cache
        )
        print(f"Fitting strict validation model for {cutoff.date()} on {len(train_groups):,} groups / {len(train_x):,} rows...", flush=True)
        model = fit_ranker(train_x, train_y, train_groups, train_weights, args)
        targets, actual, target_month = build_daily_evaluation(daily, cutoff)
        context = build_context(daily, counties, cutoff)
        feature_x, prediction_groups, candidates = make_prediction_features(context, targets)
        raw_scores = raw_lgbm_scores(model, feature_x, prediction_groups)
        lgbm_ranks = [rank_score(scores) for scores in raw_scores]
        rule_ranks = [
            rank_score(rule_candidate_scores(context, str(target.customer_id), pd.Timestamp(target.target_date), group, params))
            for target, group in zip(targets.itertuples(index=False), candidates)
        ]
        cached = baseline_cache.get(cutoff.strftime("%Y-%m-%d")) if baseline_cache is not None else None
        record: dict[str, object] = {
            "cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": str(target_month),
            "daily_samples": len(targets), "stores": int(targets["customer_id"].nunique()),
            "training_windows": "|".join(item["source_cutoff"] for item in training_detail),
            "training_rows": len(train_x), "training_groups": len(train_groups),
        }
        if cached is None:
            # Optional audit mode.  Default execution reuses the frozen report,
            # because the pure baselines have already been measured.
            rule_predictions = recommend(context.snapshot, targets, params)
            lgbm_predictions = predict_groups(model, feature_x, prediction_groups, targets, candidates, context)
            record.update({
                "candidate_recall": candidate_recall(context, targets, actual),
                "rule_macro_f1": macro_f1(rule_predictions, actual),
                "lgbm_macro_f1": macro_f1(lgbm_predictions, actual),
                "baseline_source": "recomputed full frozen baselines (audit mode)",
            })
        else:
            record.update({
                "candidate_recall": cached["candidate_recall"],
                "rule_macro_f1": cached["rule_macro_f1"],
                "lgbm_macro_f1": cached["lgbm_macro_f1"],
                "baseline_source": f"frozen report: {args.baseline_report.name}",
            })
        for weight in rule_weights:
            predictions = blend_predictions(lgbm_ranks, rule_ranks, candidates, targets, context, weight)
            record[f"blend_rule_weight_{weight:g}"] = macro_f1(predictions, actual)
        rows.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    validation = pd.DataFrame(rows)
    lgbm_column = "lgbm_macro_f1"
    blend_columns = [f"blend_rule_weight_{weight:g}" for weight in rule_weights]
    promotion = []
    for weight, column in zip(rule_weights, blend_columns):
        beats_both = bool((validation[column] > validation[lgbm_column]).all())
        promotion.append({
            "rule_weight": weight,
            "column": column,
            "beats_lgbm_on_both_windows": beats_both,
            "equal_cutoff_macro_f1": float(validation[column].mean()),
            "minimum_window_delta": float((validation[column] - validation[lgbm_column]).min()),
        })
    passing = [item for item in promotion if item["beats_lgbm_on_both_windows"]]
    selected = max(passing, key=lambda item: (item["equal_cutoff_macro_f1"], -item["rule_weight"])) if passing else None

    csv_path = OUTPUT_DIR / f"{args.prefix}.csv"
    validation.to_csv(csv_path, index=False, encoding="utf-8-sig")
    report: dict[str, object] = {
        "protocol": "strict historical M->M+2 labels; 2025-07-31->2025-09 and 2025-08-31->2025-10 only; sample F1 -> customer mean -> macro customer mean",
        "data_boundary": "Jan-Oct orders only; no embedded Nov-Dec answer is read",
        "rule_params": params.__dict__,
        "lightgbm": {"n_estimators": args.n_estimators, "num_leaves": args.num_leaves, "min_child_samples": args.min_child_samples, "threads": args.threads, "seed": args.seed},
        "recency_half_life_months": args.recency_half_life_months,
        "validation": rows,
        "promotion": promotion,
        "selected_blend": selected,
        "validation_csv": str(csv_path.relative_to(ROOT)),
    }

    if selected is None:
        report["decision"] = "No rank-score blend beat pure LightGBM on both strict windows; no December blend submission was created."
        print(report["decision"], flush=True)
    else:
        print(f"Promoted rule rank weight={selected['rule_weight']:.3f}; fitting the October-cutoff December model...", flush=True)
        train_x, train_y, train_groups, train_weights, training_detail = collect_training(
            daily, counties, source_cutoffs, FORECAST_CUTOFF, args.recency_half_life_months, cache
        )
        model = fit_ranker(train_x, train_y, train_groups, train_weights, args)
        template = pd.read_csv(TEMPLATE_PATH, dtype="string")
        december = template.loc[template["recommend_date"].str.startswith("202512", na=False), ["customer_id", "recommend_date"]].copy()
        if december.empty:
            raise ValueError("submission template does not contain December rows")
        december["target_date"] = pd.to_datetime(december["recommend_date"], format="%Y%m%d")
        context = build_context(daily, counties, FORECAST_CUTOFF)
        feature_x, prediction_groups, candidates = make_prediction_features(context, december[["customer_id", "target_date"]])
        raw_scores = raw_lgbm_scores(model, feature_x, prediction_groups)
        lgbm_ranks = [rank_score(scores) for scores in raw_scores]
        rule_ranks = [
            rank_score(rule_candidate_scores(context, str(target.customer_id), pd.Timestamp(target.target_date), group, params))
            for target, group in zip(december[["customer_id", "target_date"]].itertuples(index=False), candidates)
        ]
        predictions = blend_predictions(
            lgbm_ranks, rule_ranks, candidates, december[["customer_id", "target_date"]], context,
            float(selected["rule_weight"]),
        )
        december["recommendations"] = [
            "|".join(predictions[(str(customer), date)])
            for customer, date in zip(december["customer_id"], december["recommend_date"])
        ]
        if december["recommendations"].isna().any() or december.duplicated(["customer_id", "recommend_date"]).any():
            raise ValueError("invalid December blend output")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        december[["customer_id", "recommend_date", "recommendations"]].to_csv(args.output, index=False, encoding="utf-8-sig")
        report["decision"] = "Promoted: the selected blend beat pure LightGBM on both strict windows."
        report["final_training"] = training_detail
        report["final_output"] = str(args.output.relative_to(ROOT))
        report["final_rows"] = len(december)
        print(f"Wrote promoted December blend to {args.output}", flush=True)

    report_path = OUTPUT_DIR / f"{args.prefix}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Validation CSV: {csv_path}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
