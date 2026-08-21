"""Reproduce the embedded HTML F1 scorer without using its answer for training."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sku_set(value: str) -> set[str]:
    return {x.strip() for x in value.split("|") if x.strip()}


def macro_metrics(stores: dict[str, list[float]]) -> dict[str, float | int]:
    """Apply the official sample -> store -> macro aggregation."""
    store_scores = [(v[0] / v[3], v[1] / v[3], v[2] / v[3]) for v in stores.values()]
    count = len(store_scores)
    return {
        "stores": count,
        "macro_precision": sum(x[0] for x in store_scores) / count if count else 0.0,
        "macro_recall": sum(x[1] for x in store_scores) / count if count else 0.0,
        "macro_f1": sum(x[2] for x in store_scores) / count if count else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a submission against the embedded local fixed answer.")
    parser.add_argument(
        "--submission", type=Path, default=ROOT / "outputs" / "submission.csv",
        help="Submission CSV to score. Default: outputs/submission.csv",
    )
    parser.add_argument(
        "--report", type=Path, default=None,
        help="Optional JSON report path. Default: reports/<submission-stem>_score_by_month.json",
    )
    args = parser.parse_args()
    submission_path = args.submission if args.submission.is_absolute() else ROOT / args.submission
    if not submission_path.is_file():
        raise FileNotFoundError(f"submission file does not exist: {submission_path}")
    html = (ROOT / "submission_F1_scoring_system_fixed_answer.html").read_text(encoding="utf-8")
    match = re.search(r'<script type="text/plain" id="embeddedAnswer">(.*?)</script>', html, flags=re.S)
    if not match:
        raise RuntimeError("embedded answer not found")
    answers = list(csv.DictReader(io.StringIO(match.group(1).strip())))
    with submission_path.open(encoding="utf-8-sig", newline="") as handle:
        submissions = list(csv.DictReader(handle))
    submission_map = {(r["customer_id"].strip(), r["recommend_date"].strip()): sku_set(r.get("recommendations", "")) for r in submissions}
    answer_keys = set()
    stores: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    stores_by_month: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0.0, 0.0]))
    samples_by_month: dict[str, int] = defaultdict(int)
    missing = 0
    for row in answers:
        key = (row["customer_id"].strip(), row["recommend_date"].strip())
        answer_keys.add(key)
        actual = sku_set(row.get("recommendations", ""))
        predicted = submission_map.get(key, set())
        hit = len(actual & predicted)
        acceptance = hit / len(predicted) if predicted else 0.0
        hit_rate = hit / len(actual) if actual else 0.0
        f1 = 2 * acceptance * hit_rate / (acceptance + hit_rate) if acceptance + hit_rate else 0.0
        if key not in submission_map:
            missing += 1
        agg = stores[key[0]]
        agg[0] += acceptance
        agg[1] += hit_rate
        agg[2] += f1
        agg[3] += 1
        month = key[1][:6]
        month_agg = stores_by_month[month][key[0]]
        month_agg[0] += acceptance
        month_agg[1] += hit_rate
        month_agg[2] += f1
        month_agg[3] += 1
        samples_by_month[month] += 1
    extra = sum(key not in answer_keys for key in submission_map)
    overall = macro_metrics(stores)
    month_metrics = {
        month: {"samples": samples_by_month[month], **macro_metrics(month_stores)}
        for month, month_stores in sorted(stores_by_month.items())
    }
    print(f"answer_samples={len(answers)}")
    print(f"submission_samples={len(submissions)}")
    print(f"stores={overall['stores']}")
    print(f"missing_submission_samples={missing}")
    print(f"extra_submission_samples={extra}")
    print(f"acceptance_rate={overall['macro_precision']:.6f}")
    print(f"hit_rate={overall['macro_recall']:.6f}")
    print(f"f1={overall['macro_f1']:.6f}")
    print("monthly_macro_metrics:")
    for month, metrics in month_metrics.items():
        print(
            f"  {month}: samples={metrics['samples']}, stores={metrics['stores']}, "
            f"precision={metrics['macro_precision']:.6f}, recall={metrics['macro_recall']:.6f}, f1={metrics['macro_f1']:.6f}"
        )
    report_path = args.report or ROOT / "reports" / f"{submission_path.stem}_score_by_month.json"
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"overall": overall, "months": month_metrics}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"monthly_report={report_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
