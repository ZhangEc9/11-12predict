"""Assemble the locked November and December predictions into one submission.

This is deliberately a lightweight, deterministic step: the two monthly CSVs
are the selected model outputs and the official template defines the final row
order.  It never trains a model or reads the embedded answer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from scripts.data_paths import SUBMISSION_TEMPLATE_PATH


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
TEMPLATE = SUBMISSION_TEMPLATE_PATH
KEYS = ["customer_id", "recommend_date"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assemble the locked Nov-Dec final submission.")
    parser.add_argument(
        "--november",
        type=Path,
        default=PACKAGE_ROOT / "monthly_predictions" / "submission_november_rule_w0p7_lgbm.csv",
    )
    parser.add_argument(
        "--december",
        type=Path,
        default=PACKAGE_ROOT / "monthly_predictions" / "submission_december_far_rule_w0p4_lgbm.csv",
    )
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "outputs" / "submission_final.csv")
    return parser.parse_args()


def read_month(path: Path, month: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype="string", encoding="utf-8-sig")
    required = KEYS + ["recommendations"]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    frame = frame[required].copy()
    if frame.duplicated(KEYS).any() or frame["recommendations"].isna().any():
        raise ValueError(f"{path} has duplicate keys or empty recommendations")
    if not frame["recommend_date"].str.startswith(month, na=False).all():
        raise ValueError(f"{path} must contain only {month} rows")
    counts = frame["recommendations"].str.split("|").map(len)
    if not counts.isin({5, 8}).all():
        raise ValueError(f"{path} contains recommendation lists other than 5 or 8 SKUs")
    return frame


def main() -> int:
    args = parse_args()
    template = pd.read_csv(TEMPLATE, dtype="string", encoding="utf-8-sig")[KEYS]
    november = read_month(args.november, "202511")
    december = read_month(args.december, "202512")
    sources = pd.concat([november, december], ignore_index=True)
    final = template.merge(sources, on=KEYS, how="left", validate="one_to_one")
    if len(final) != len(template) or final["recommendations"].isna().any():
        raise ValueError("monthly model outputs do not fully cover the official submission template")
    if set(map(tuple, sources[KEYS].to_numpy())) != set(map(tuple, template[KEYS].to_numpy())):
        raise ValueError("monthly model outputs contain unexpected submission keys")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(json.dumps({"output": str(args.output), "rows": len(final)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
