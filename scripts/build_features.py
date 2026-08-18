"""Build leakage-safe customer, SKU, and customer-SKU features at 2025-10-31."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "TRAIN_01_10"
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
RETURNS_PATH = ROOT / "outputs" / "returns_orders.csv"
FEATURE_DIR = ROOT / "outputs" / "features"
REPORT_DIR = ROOT / "reports"
AS_OF = pd.Timestamp("2025-10-31")
WINDOWS = (7, 28, 56, 90)


def _window_aggregate(frame: pd.DataFrame, keys: list[str], value: str, days: int) -> pd.Series:
    cutoff = AS_OF - pd.Timedelta(days=days - 1)
    return frame.loc[frame["_date"] >= cutoff].groupby(keys, sort=False)[value].sum()


def _add_window_features(target: pd.DataFrame, frame: pd.DataFrame, keys: list[str], prefix: str) -> None:
    for days in WINDOWS:
        qty = _window_aggregate(frame, keys, "amount", days)
        rows = _window_aggregate(frame, keys, "order_rows", days)
        target[f"{prefix}_qty_{days}d"] = target.set_index(keys).index.map(qty).fillna(0).astype("float32")
        target[f"{prefix}_order_rows_{days}d"] = target.set_index(keys).index.map(rows).fillna(0).astype("int32")


def _interval_stats(frame: pd.DataFrame, keys: list[str], date_name: str) -> pd.DataFrame:
    dates = frame[keys + ["_date"]].drop_duplicates().sort_values(keys + ["_date"])
    dates["_gap_days"] = dates.groupby(keys, sort=False)["_date"].diff().dt.days
    return dates.groupby(keys, as_index=False)['_gap_days'].agg(
        avg_interval_days="mean", interval_std_days="std", repeat_intervals="count"
    )


def main() -> int:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    usecols = ["order_date", "customer_id", "material_code", "amount", "order_rows"]
    daily = pd.read_csv(
        DAILY_PATH, usecols=usecols, dtype={"order_date": "string", "customer_id": "string", "material_code": "string", "amount": "float32", "order_rows": "int32"}, encoding="utf-8-sig"
    )
    daily["_date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    daily = daily[daily["_date"] <= AS_OF].copy()
    daily["_weekday"] = daily["_date"].dt.dayofweek.astype("int8")

    holiday = pd.read_csv(DATA_DIR / "holiday_data.csv", dtype="string")
    holiday["_date"] = pd.to_datetime(holiday["KEY_DATE"], format="%Y%m%d", errors="coerce")
    holiday_map = holiday.set_index("_date")[["ISHOLIDAY", "is_weekend"]].rename(columns={"ISHOLIDAY": "is_holiday"})
    daily = daily.join(holiday_map, on="_date")
    daily["is_holiday"] = daily["is_holiday"].eq("Y").astype("int8")
    daily["is_weekend"] = pd.to_numeric(daily["is_weekend"], errors="coerce").fillna(daily["_weekday"].ge(5)).astype("int8")

    products = pd.read_csv(DATA_DIR / "products.csv", dtype="string").drop_duplicates("sku_code")
    mapping = pd.read_csv(DATA_DIR / "spu_sku_mapping.csv", dtype="string").drop_duplicates("sku_id")
    mapping = mapping.rename(columns={"sku_id": "material_code", "spu_id": "spu_id"})[["material_code", "spu_id"]]
    optional = pd.read_csv(DATA_DIR / "opt.sku_detail.csv", dtype="string").drop_duplicates("中可物料号")
    optional = optional.rename(columns={"中可物料号": "material_code", "新品": "is_new"})
    mandatory_cols = [c for c in ["GT必备SKU", "MINI必备SKU", "餐饮必备SKU"] if c in optional.columns]
    if mandatory_cols:
        optional["is_mandatory"] = optional[mandatory_cols].notna().any(axis=1).astype("int8")
    else:
        optional["is_mandatory"] = 0
    optional = optional[["material_code", "is_new", "is_mandatory"]]
    sku_attrs = products.rename(columns={"sku_code": "material_code"}).merge(mapping, on="material_code", how="left").merge(optional, on="material_code", how="left")
    keep_attrs = [c for c in ["material_code", "spu_id", "category_code", "category_name", "brand_code", "brand_name", "packing_capy_name", "bottle_cnt", "taste_code", "taste_name", "is_new", "is_mandatory"] if c in sku_attrs.columns]
    sku_attrs = sku_attrs[keep_attrs].drop_duplicates("material_code")
    sku_attrs["is_new"] = sku_attrs.get("is_new", pd.Series(dtype="string")).fillna("").ne("").astype("int8")
    sku_attrs["is_mandatory"] = pd.to_numeric(sku_attrs.get("is_mandatory", 0), errors="coerce").fillna(0).astype("int8")
    for col in sku_attrs.columns:
        if col not in {"material_code", "bottle_cnt", "is_new", "is_mandatory"}:
            sku_attrs[col] = sku_attrs[col].fillna("<unknown>")
    if "bottle_cnt" in sku_attrs.columns:
        sku_attrs["bottle_cnt"] = pd.to_numeric(sku_attrs["bottle_cnt"], errors="coerce").fillna(0)

    # Pair-level table is the reusable base for both customer and SKU summaries.
    pair = daily.groupby(["customer_id", "material_code"], as_index=False).agg(
        first_purchase_date=("_date", "min"), last_purchase_date=("_date", "max"), active_days=("_date", "nunique"),
        order_rows=("order_rows", "sum"), total_qty=("amount", "sum"), avg_daily_qty=("amount", "mean")
    )
    pair["recency_days"] = (AS_OF - pair["last_purchase_date"]).dt.days.astype("int16")
    pair["purchase_in_28d"] = (pair["recency_days"] < 28).astype("int8")
    pair["purchase_in_56d"] = (pair["recency_days"] < 56).astype("int8")
    pair["purchase_in_90d"] = (pair["recency_days"] < 90).astype("int8")
    pair_interval = _interval_stats(daily, ["customer_id", "material_code"], "_date")
    pair = pair.merge(pair_interval, on=["customer_id", "material_code"], how="left")
    _add_window_features(pair, daily, ["customer_id", "material_code"], "pair")
    pair["pair_avg_interval_days"] = pair.pop("avg_interval_days").fillna(0).astype("float32")
    pair["pair_interval_std_days"] = pair.pop("interval_std_days").fillna(0).astype("float32")
    pair["pair_share_of_customer_qty"] = pair["total_qty"] / pair.groupby("customer_id")["total_qty"].transform("sum")
    pair["pair_share_of_sku_qty"] = pair["total_qty"] / pair.groupby("material_code")["total_qty"].transform("sum")

    customer_dates = daily[["customer_id", "_date"]].drop_duplicates()
    customer = daily.groupby("customer_id", as_index=False).agg(
        customer_first_purchase_date=("_date", "min"), customer_last_purchase_date=("_date", "max"), customer_active_days=("_date", "nunique"),
        customer_order_rows=("order_rows", "sum"), customer_total_qty=("amount", "sum"),
        customer_distinct_skus=("material_code", "nunique"),
    )
    customer["customer_recency_days"] = (AS_OF - customer["customer_last_purchase_date"]).dt.days.astype("int16")
    customer["customer_avg_daily_qty"] = customer["customer_total_qty"] / customer["customer_active_days"]
    _add_window_features(customer, daily, ["customer_id"], "customer")
    customer_interval = _interval_stats(customer_dates, ["customer_id"], "_date").rename(columns={"avg_interval_days": "customer_avg_interval_days", "interval_std_days": "customer_interval_std_days"})
    customer = customer.merge(customer_interval, on="customer_id", how="left")
    customer[["customer_avg_interval_days", "customer_interval_std_days"]] = customer[["customer_avg_interval_days", "customer_interval_std_days"]].fillna(0)
    customer["customer_active_months"] = daily.assign(_month=daily["_date"].dt.to_period("M")).groupby("customer_id")["_month"].nunique().reindex(customer["customer_id"]).to_numpy()
    holiday_qty = daily.loc[daily["is_holiday"].eq(1)].groupby("customer_id")["amount"].sum()
    weekend_qty = daily.loc[daily["is_weekend"].eq(1)].groupby("customer_id")["amount"].sum()
    customer["customer_holiday_qty_share"] = customer["customer_id"].map(holiday_qty).fillna(0) / customer["customer_total_qty"]
    customer["customer_weekend_qty_share"] = customer["customer_id"].map(weekend_qty).fillna(0) / customer["customer_total_qty"]
    customer["customer_sku_concentration"] = pair.groupby("customer_id")["total_qty"].max().reindex(customer["customer_id"]).to_numpy() / customer["customer_total_qty"]
    customer["customer_repeat_pair_rate"] = pair.assign(_repeat=pair["active_days"].ge(2)).groupby("customer_id")["_repeat"].mean().reindex(customer["customer_id"]).to_numpy()
    customer["customer_qty_trend_28_vs_prev28"] = customer["customer_qty_28d"] / (customer["customer_qty_56d"] - customer["customer_qty_28d"] + 1.0)

    sku = daily.groupby("material_code", as_index=False).agg(
        sku_first_purchase_date=("_date", "min"), sku_last_purchase_date=("_date", "max"), sku_active_days=("_date", "nunique"),
        sku_order_rows=("order_rows", "sum"), sku_total_qty=("amount", "sum"), sku_distinct_customers=("customer_id", "nunique")
    )
    sku["sku_recency_days"] = (AS_OF - sku["sku_last_purchase_date"]).dt.days.astype("int16")
    sku["sku_avg_daily_qty"] = sku["sku_total_qty"] / sku["sku_active_days"]
    _add_window_features(sku, daily, ["material_code"], "sku")
    sku_dates = daily[["material_code", "_date"]].drop_duplicates()
    sku_interval = _interval_stats(sku_dates, ["material_code"], "_date").rename(columns={"avg_interval_days": "sku_avg_interval_days", "interval_std_days": "sku_interval_std_days"})
    sku = sku.merge(sku_interval, on="material_code", how="left")
    sku[["sku_avg_interval_days", "sku_interval_std_days"]] = sku[["sku_avg_interval_days", "sku_interval_std_days"]].fillna(0)
    sku["sku_repeat_customer_rate"] = pair.assign(_repeat=pair["active_days"].ge(2)).groupby("material_code")["_repeat"].mean().reindex(sku["material_code"]).to_numpy()
    sku["sku_customer_concentration"] = pair.groupby("material_code")["total_qty"].max().reindex(sku["material_code"]).to_numpy() / sku["sku_total_qty"]
    sku["sku_qty_trend_28_vs_prev28"] = sku["sku_qty_28d"] / (sku["sku_qty_56d"] - sku["sku_qty_28d"] + 1.0)
    sku = sku.merge(sku_attrs, on="material_code", how="left")
    for col in sku.columns:
        if sku[col].dtype == "object" or pd.api.types.is_string_dtype(sku[col]):
            sku[col] = sku[col].fillna("<unknown>")
    for col in ["bottle_cnt", "is_new", "is_mandatory"]:
        if col in sku.columns:
            sku[col] = pd.to_numeric(sku[col], errors="coerce").fillna(0)

    returns = pd.read_csv(RETURNS_PATH, usecols=["customer_id", "material_code", "amount"], dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig")
    return_customer = returns.assign(_return_qty=returns["amount"].abs()).groupby("customer_id")['_return_qty'].sum()
    return_sku = returns.assign(_return_qty=returns["amount"].abs()).groupby("material_code")['_return_qty'].sum()
    customer["customer_return_qty"] = customer["customer_id"].map(return_customer).fillna(0)
    customer["customer_return_qty_share"] = customer["customer_return_qty"] / customer["customer_total_qty"]
    sku["sku_return_qty"] = sku["material_code"].map(return_sku).fillna(0)
    sku["sku_return_qty_share"] = sku["sku_return_qty"] / sku["sku_total_qty"]

    # Keep stable, machine-readable date strings in CSV outputs.
    for frame in (pair, customer, sku):
        for col in frame.columns:
            if col.endswith("_date"):
                frame[col] = pd.to_datetime(frame[col]).dt.strftime("%Y-%m-%d")
        frame.replace([np.inf, -np.inf], np.nan, inplace=True)

    pair.to_csv(FEATURE_DIR / "customer_sku_features.csv", index=False, encoding="utf-8-sig")
    customer.to_csv(FEATURE_DIR / "customer_features.csv", index=False, encoding="utf-8-sig")
    sku.to_csv(FEATURE_DIR / "sku_features.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "as_of": AS_OF.strftime("%Y-%m-%d"), "source": str(DAILY_PATH.relative_to(ROOT)),
        "customer_rows": len(customer), "sku_rows": len(sku), "customer_sku_rows": len(pair),
        "windows_days": list(WINDOWS), "leakage_policy": "features use cleaned orders on or before as_of only",
        "files": {"customer": "outputs/features/customer_features.csv", "sku": "outputs/features/sku_features.csv", "customer_sku": "outputs/features/customer_sku_features.csv"},
    }
    with (REPORT_DIR / "feature_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
