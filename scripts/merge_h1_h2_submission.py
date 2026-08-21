"""Merge November model 1 and December model 3 into the final submission."""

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
REQUIRED_CONFIDENCE_COLUMNS = [
    "customer_id", "recommend_date", "confidence", "confidence_level", "recommendation_count", "selected_margin",
]


def load_prediction(path: Path, month: int, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} prediction file does not exist: {path}")
    frame = pd.read_csv(path, dtype="string", encoding="utf-8-sig")
    required = set(KEYS + ["recommendations"])
    if missing := required - set(frame.columns):
        raise ValueError(f"{label} prediction is missing columns: {sorted(missing)}")
    frame = frame[KEYS + ["recommendations"]].copy()
    dates = pd.to_datetime(frame["recommend_date"], format="%Y%m%d", errors="coerce")
    if dates.isna().any() or not dates.dt.month.eq(month).all():
        raise ValueError(f"{label} prediction must contain only valid month-{month} keys")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{label} prediction has duplicate submission keys")
    if frame["recommendations"].isna().any() or frame["recommendations"].str.split("|").map(len).ne(8).any():
        raise ValueError(f"{label} prediction must provide exactly eight SKU codes for every row")
    return frame


def load_confidence(path: Path, month: int, label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{label} confidence file does not exist: {path}")
    frame = pd.read_csv(path, dtype={"customer_id": "string", "recommend_date": "string"}, encoding="utf-8-sig")
    if missing := set(REQUIRED_CONFIDENCE_COLUMNS) - set(frame.columns):
        raise ValueError(f"{label} confidence is missing columns: {sorted(missing)}")
    dates = pd.to_datetime(frame["recommend_date"], format="%Y%m%d", errors="coerce")
    if dates.isna().any() or not dates.dt.month.eq(month).all() or frame.duplicated(KEYS).any():
        raise ValueError(f"{label} confidence must contain unique, valid month-{month} keys")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Build final Nov-Dec submission from horizon-specific models.")
    parser.add_argument("--november", type=Path, default=OUTPUT_DIR / "submission_h1_fixed_k8_november.csv")
    parser.add_argument("--december", type=Path, default=OUTPUT_DIR / "submission_h2_second_month.csv")
    parser.add_argument("--november-confidence", type=Path, default=OUTPUT_DIR / "prediction_confidence_h1_fixed_k8_november.csv")
    parser.add_argument("--december-confidence", type=Path, default=OUTPUT_DIR / "prediction_confidence_h2_second_month.csv")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "submission.csv")
    parser.add_argument("--confidence-output", type=Path, default=OUTPUT_DIR / "prediction_confidence_final.csv")
    args = parser.parse_args()

    template = pd.read_csv(TRAIN_DIR / "submission.csv", dtype="string", encoding="utf-8-sig")[KEYS]
    template_dates = pd.to_datetime(template["recommend_date"], format="%Y%m%d", errors="coerce")
    if template_dates.isna().any() or not template_dates.dt.month.isin([11, 12]).all() or template.duplicated(KEYS).any():
        raise ValueError("official template must contain unique, valid November/December keys")

    november = load_prediction(args.november, 11, "November model 1")
    december = load_prediction(args.december, 12, "December model 3")
    combined = pd.concat([november, december], ignore_index=True)
    final = template.merge(combined, on=KEYS, how="left", validate="one_to_one")
    if final["recommendations"].isna().any() or len(final) != len(template):
        raise ValueError("month outputs do not cover every official template key")
    if set(map(tuple, combined[KEYS].to_numpy())) != set(map(tuple, template[KEYS].to_numpy())):
        raise ValueError("month outputs include keys outside the official template")

    november_confidence = load_confidence(args.november_confidence, 11, "November model 1")
    december_confidence = load_confidence(args.december_confidence, 12, "December model 3")
    confidence = pd.concat([november_confidence, december_confidence], ignore_index=True)
    confidence = template.merge(confidence, on=KEYS, how="left", validate="one_to_one")
    if confidence["confidence"].isna().any():
        raise ValueError("confidence outputs do not cover every official template key")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.confidence_output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output, index=False, encoding="utf-8-sig")
    confidence.to_csv(args.confidence_output, index=False, encoding="utf-8-sig")
    REPORT_DIR.mkdir(exist_ok=True)
    report = {
        "final_submission": str(args.output.relative_to(ROOT)),
        "final_confidence": str(args.confidence_output.relative_to(ROOT)),
        "models": {"2025-11": "h1_fixed_k8_november", "2025-12": "h2_second_month_time_decay_fixed_k8"},
        "rows": len(final), "customers": int(final["customer_id"].nunique()),
        "months": final["recommend_date"].str[:6].value_counts().sort_index().to_dict(),
        "recommendation_count": 8,
        "confidence_distribution": confidence["confidence_level"].value_counts().to_dict(),
        "validation": "exact official-key coverage, no duplicate keys, eight SKUs per prediction",
    }
    report_path = REPORT_DIR / "final_submission_manifest.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
