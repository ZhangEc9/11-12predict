"""Generate explicitly experimental December rule/LightGBM rank blends.

This intentionally does not rerun the strict September/October validation.
It reuses that completed validation only as provenance, trains the final
October-cutoff LightGBM once, then writes one December CSV for each requested
rule rank weight.  These files are experiments, not promoted candidates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from time_decay_model import load_customer_counties, load_daily_orders
from train_lgbm_ranker import load_rule_params, make_prediction_features, parse_dates, build_context
from run_strict_lgbm_rule_blend import (
    DEFAULT_SOURCES,
    FORECAST_CUTOFF,
    OUTPUT_DIR,
    TEMPLATE_PATH,
    blend_predictions,
    collect_training,
    fit_ranker,
    rank_score,
    raw_lgbm_scores,
    rule_candidate_scores,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VALIDATION = OUTPUT_DIR / "strict_lgbm_rule_rank_blend.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write experimental December rule/LightGBM blends without rerunning historical validation."
    )
    parser.add_argument("--weights", default="0.4,0.5", help="Comma-separated rule rank weights strictly between 0 and 1.")
    parser.add_argument("--source-cutoffs", default=DEFAULT_SOURCES)
    parser.add_argument("--rule-params", type=Path, default=ROOT / "config" / "daily_rule_best.json")
    parser.add_argument("--validation-report", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--recency-half-life-months", type=float, default=2.0)
    parser.add_argument("--n-estimators", type=int, default=350)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--min-child-samples", type=int, default=40)
    parser.add_argument("--threads", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--output-stem", type=Path,
        default=OUTPUT_DIR / "submission_december_lgbm_rule_rank_experimental",
        help="Each weight receives <stem>_w0p4.csv, etc.",
    )
    return parser.parse_args()


def parse_weights(value: str) -> list[float]:
    result = sorted(set(float(part.strip()) for part in value.split(",") if part.strip()))
    if not result or any(weight <= 0 or weight >= 1 for weight in result):
        raise ValueError("--weights must contain rule weights strictly between 0 and 1")
    return result


def weight_label(weight: float) -> str:
    return f"w{weight:g}".replace(".", "p")


def read_validation(path: Path, weights: list[float]) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Strict validation report not found: {path}. Run the strict validation before experimental generation.")
    report = json.loads(path.read_text(encoding="utf-8"))
    validation = report.get("validation")
    if not isinstance(validation, list) or len(validation) != 2:
        raise ValueError("validation report does not contain the required strict September/October results")
    available = {str(item) for item in report.get("promotion", [])}
    # The validation itself is not a gate here, but weights must be traceable to
    # the completed report so an experiment cannot be mistaken for a promotion.
    for weight in weights:
        column = f"blend_rule_weight_{weight:g}"
        if not all(isinstance(row, dict) and column in row for row in validation):
            raise ValueError(f"weight {weight:g} was not evaluated in {path}; rerun strict validation with that weight first")
    return report


def main() -> int:
    args = parse_args()
    if args.recency_half_life_months <= 0:
        raise ValueError("--recency-half-life-months must be positive")
    weights = parse_weights(args.weights)
    validation = read_validation(args.validation_report, weights)
    source_cutoffs = parse_dates(args.source_cutoffs).sort_values()
    params = load_rule_params(args.rule_params)
    daily = load_daily_orders()
    counties = load_customer_counties()
    cache: dict = {}
    print("Preparing final October-cutoff training data once for all experimental weights...", flush=True)
    train_x, train_y, groups, sample_weights, training_detail = collect_training(
        daily, counties, source_cutoffs, FORECAST_CUTOFF, args.recency_half_life_months, cache
    )
    print(f"Fitting final LightGBM once on {len(groups):,} groups / {len(train_x):,} rows...", flush=True)
    model = fit_ranker(train_x, train_y, groups, sample_weights, args)

    template = pd.read_csv(TEMPLATE_PATH, dtype="string")
    december = template.loc[template["recommend_date"].str.startswith("202512", na=False), ["customer_id", "recommend_date"]].copy()
    if december.empty:
        raise ValueError("submission template does not contain December rows")
    december["target_date"] = pd.to_datetime(december["recommend_date"], format="%Y%m%d")
    context = build_context(daily, counties, FORECAST_CUTOFF)
    features, prediction_groups, candidates = make_prediction_features(context, december[["customer_id", "target_date"]])
    lgbm_ranks = [rank_score(values) for values in raw_lgbm_scores(model, features, prediction_groups)]
    rule_ranks = [
        rank_score(rule_candidate_scores(context, str(target.customer_id), pd.Timestamp(target.target_date), group, params))
        for target, group in zip(december[["customer_id", "target_date"]].itertuples(index=False), candidates)
    ]

    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[dict[str, object]] = []
    for weight in weights:
        predictions = blend_predictions(
            lgbm_ranks, rule_ranks, candidates, december[["customer_id", "target_date"]], context, weight
        )
        frame = december[["customer_id", "recommend_date"]].copy()
        frame["recommendations"] = [
            "|".join(predictions[(str(customer), date)])
            for customer, date in zip(frame["customer_id"], frame["recommend_date"])
        ]
        if frame.duplicated(["customer_id", "recommend_date"]).any() or frame["recommendations"].isna().any():
            raise ValueError(f"invalid output for rule weight {weight:g}")
        output = args.output_stem.parent / f"{args.output_stem.name}_{weight_label(weight)}.csv"
        frame.to_csv(output, index=False, encoding="utf-8-sig")
        outputs.append({"rule_weight": weight, "output": str(output.relative_to(ROOT)), "rows": len(frame)})
        print(f"Wrote experimental weight {weight:g}: {output}", flush=True)

    report = {
        "status": "experimental; not promoted by the strict two-window rule",
        "validation_report": str(args.validation_report.relative_to(ROOT)),
        "strict_validation_decision": validation.get("decision"),
        "forecast_cutoff": FORECAST_CUTOFF.strftime("%Y-%m-%d"),
        "forecast_month": "2025-12",
        "rule_params": params.__dict__,
        "lightgbm": {"n_estimators": args.n_estimators, "num_leaves": args.num_leaves, "min_child_samples": args.min_child_samples, "threads": args.threads, "seed": args.seed},
        "recency_half_life_months": args.recency_half_life_months,
        "training": training_detail,
        "outputs": outputs,
        "warning": "These files bypass the two-window promotion gate at the user's explicit request; compare them separately and do not replace the frozen main candidate without review.",
    }
    report_path = args.output_stem.parent / f"{args.output_stem.name}_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Experimental report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
