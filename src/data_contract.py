"""Shared schema and validation rules for the recommendation task."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ORDER_COLUMNS = [
    "bottler_code",
    "sales_vch",
    "order_date",
    "customer_id",
    "material_code",
    "amount",
    "gross_income",
    "order_stat",
]
SUBMISSION_COLUMNS = ["customer_id", "recommend_date", "recommendations"]


def validate_submission_template(path: str | Path) -> pd.DataFrame:
    """Load and validate the submission key space without changing its values."""
    frame = pd.read_csv(path, dtype="string")
    missing = [column for column in SUBMISSION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"submission 缺少字段: {missing}")
    keys = frame[["customer_id", "recommend_date"]]
    if keys.isna().any().any():
        raise ValueError("submission 的 customer_id/recommend_date 不能为空")
    if keys.duplicated().any():
        raise ValueError("submission 存在重复 customer_id + recommend_date")
    return frame


def validate_orders_header(path: str | Path) -> None:
    """Validate only the header so this check remains cheap for the 285 MB file."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [column for column in ORDER_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"orders 缺少字段: {missing}")
