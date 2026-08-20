"""Merge the frozen November model and selected December LGBM/rule candidate.

Unlike the legacy merger, this preserves the December model's deliberate
five-SKU output for customers with no order history.  Every other customer
keeps eight SKU recommendations.  The official template keys remain the
source of truth for final row ordering and coverage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "TRAIN_01_10"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
KEYS = ["customer_id", "recommend_date"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final Nov-Dec submission from H1 and selected December blend.")
    parser.add_argument("--november", type=Path, default=OUTPUT_DIR / "submission_h1_fixed_k8_november.csv")
    parser.add_argument(
        "--december", type=Path,
        default=ROOT / "practice2" / "outputs" / "submission_december_lgbm_rule_rank_experimental_w0p4.csv",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "submission.csv")
    parser.add_argument("--report", type=Path, default=REPORT_DIR / "final_submission_h1_lgbm_rule_w0p4_manifest.json")
    return parser.parse_args()


def read_month(path: Path, month: str, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    frame = pd.read_csv(path, dtype="string", encoding="utf-8-sig")
    required = KEYS + ["recommendations"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(missing)}")
    frame = frame[required].copy()
    if frame.duplicated(KEYS).any() or frame["recommendations"].isna().any():
        raise ValueError(f"{label} has duplicate keys or empty recommendations")
    if not frame["recommend_date"].str.startswith(month, na=False).all():
        raise ValueError(f"{label} must contain only {month} keys")
    lengths = frame["recommendations"].str.split("|").map(len)
    allowed = {8} if month == "202511" else {5, 8}
    if not lengths.isin(allowed).all():
        invalid = int((~lengths.isin(allowed)).sum())
        raise ValueError(f"{label} has {invalid} rows with unsupported recommendation counts")
    return frame


def main() -> int:
    args = parse_args()
    template = pd.read_csv(TRAIN_DIR / "submission.csv", dtype="string", encoding="utf-8-sig")[KEYS]
    if template.duplicated(KEYS).any() or not template["recommend_date"].str[:6].isin(["202511", "202512"]).all():
        raise ValueError("official submission template has invalid or duplicate Nov-Dec keys")
    november = read_month(args.november, "202511", "November model 1")
    december = read_month(args.december, "202512", "December 0.4 blend")
    combined = pd.concat([november, december], ignore_index=True)
    final = template.merge(combined, on=KEYS, how="left", validate="one_to_one")
    if len(final) != len(template) or final["recommendations"].isna().any():
        raise ValueError("source month predictions do not cover every official template key")
    if set(map(tuple, combined[KEYS].to_numpy())) != set(map(tuple, template[KEYS].to_numpy())):
        raise ValueError("source predictions include keys outside the official template")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output, index=False, encoding="utf-8-sig")
    counts = final.assign(recommendation_count=final["recommendations"].str.split("|").map(len))
    report = {
        "status": "final candidate: frozen November H1 + experimental December LightGBM/rule rank blend weight 0.4",
        "sources": {"november": str(args.november), "december": str(args.december)},
        "output": str(args.output),
        "rows": len(final),
        "customers": int(final["customer_id"].nunique()),
        "month_rows": final["recommend_date"].str[:6].value_counts().sort_index().to_dict(),
        "recommendation_count_by_month": {
            month: {str(k): int(v) for k, v in frame["recommendation_count"].value_counts().sort_index().items()}
            for month, frame in counts.groupby(counts["recommend_date"].str[:6])
        },
        "validation": "template key coverage, no duplicate keys, Nov=8 SKUs; Dec=5 or 8 SKUs by cold-start policy",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
