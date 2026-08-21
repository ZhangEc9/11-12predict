"""Build historical prediction samples using the production scoring granularity."""

from __future__ import annotations

import pandas as pd


def build_daily_evaluation(
    daily: pd.DataFrame, cutoff: pd.Timestamp
) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]], pd.Period]:
    """Build M+2 daily SKU labels from a history cutoff at the end of month M.

    Every customer-day with a future order is one prediction sample. This
    matches the scorer: sample F1, then mean within customer, then equal-weight
    mean across customers.
    """
    target_month = cutoff.to_period("M") + 2
    target_start = target_month.start_time
    target_end = target_month.end_time.normalize()
    future = daily.loc[(daily["date"] >= target_start) & (daily["date"] <= target_end)]
    labels = future.groupby(["customer_id", "date"], as_index=False)["material_code"].agg(
        lambda values: set(values.astype(str))
    )
    labels["customer_id"] = labels["customer_id"].astype(str)
    labels["date_key"] = labels["date"].dt.strftime("%Y%m%d")
    targets = labels.rename(columns={"date": "target_date"})[["customer_id", "target_date"]]
    actual = {
        (customer, date_key): sku_set
        for customer, date_key, sku_set in zip(labels["customer_id"], labels["date_key"], labels["material_code"])
    }
    return targets, actual, target_month
