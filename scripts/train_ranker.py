"""Train and validate a lightweight LambdaRank model on rolling monthly snapshots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker

ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
COORD_PATH = ROOT / "TRAIN_01_10" / "opt.customers_coordinates.csv"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "outputs" / "models"
TRAIN_CUTOFFS = pd.to_datetime(["2025-06-30", "2025-07-31", "2025-08-31"])
VALID_CUTOFF = pd.Timestamp("2025-09-30")
TOP_GLOBAL = 30
TOP_GROUP = 30
TOP_KS = (3, 5, 10)
FEATURES = [
    "age_days", "log_pair_qty", "log_pair_rows", "active_days", "decay_score", "qty_28d", "qty_90d",
    "customer_log_qty", "customer_active_days", "customer_qty_28d", "customer_qty_90d", "customer_distinct_skus",
    "sku_log_qty", "sku_active_days", "sku_qty_28d", "sku_qty_90d", "sku_distinct_customers", "group_log_qty", "global_log_qty",
    "is_history", "is_group_top", "is_global_top",
]


def make_snapshot(daily: pd.DataFrame, cutoff: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    target_end = cutoff + pd.offsets.MonthEnd(1)
    hist = daily.loc[daily["date"] <= cutoff].copy()
    future = daily.loc[(daily["date"] > cutoff) & (daily["date"] <= target_end)]
    actual = future.groupby("customer_id")["material_code"].agg(lambda x: set(x)).to_dict()
    active_customers = set(actual)

    pair = hist.groupby(["customer_id", "material_code"], as_index=False).agg(
        last_date=("date", "max"), total_qty=("amount", "sum"), order_rows=("order_rows", "sum"), active_days=("date", "nunique")
    )
    pair["age_days"] = (cutoff - pair["last_date"]).dt.days
    pair["log_pair_qty"] = np.log1p(pair["total_qty"])
    pair["log_pair_rows"] = np.log1p(pair["order_rows"])
    pair["decay_score"] = np.log1p(pair["total_qty"]) * np.exp(-pair["age_days"] / 30.0)
    for days in (28, 90):
        recent = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=days)]
        pair[f"qty_{days}d"] = recent.groupby(["customer_id", "material_code"])["amount"].sum().reindex(pd.MultiIndex.from_frame(pair[["customer_id", "material_code"]])).fillna(0).to_numpy()

    customer = hist.groupby("customer_id", as_index=False).agg(customer_total_qty=("amount", "sum"), customer_active_days=("date", "nunique"), customer_distinct_skus=("material_code", "nunique"))
    for days in (28, 90):
        recent = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=days)]
        customer[f"customer_qty_{days}d"] = recent.groupby("customer_id")["amount"].sum().reindex(customer["customer_id"]).fillna(0).to_numpy()
    customer["customer_log_qty"] = np.log1p(customer["customer_total_qty"])
    pair = pair.merge(customer, on="customer_id", how="left")

    sku_agg = hist.groupby("material_code", as_index=False).agg(sku_total_qty=("amount", "sum"), sku_active_days=("date", "nunique"), sku_distinct_customers=("customer_id", "nunique"))
    for days in (28, 90):
        recent = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=days)]
        sku_agg[f"sku_qty_{days}d"] = recent.groupby("material_code")["amount"].sum().reindex(sku_agg["material_code"]).fillna(0).to_numpy()
    sku_agg["sku_log_qty"] = np.log1p(sku_agg["sku_total_qty"])
    pair = pair.merge(sku_agg, on="material_code", how="left")

    global_scores = hist.groupby("material_code")["amount"].sum().sort_values(ascending=False)
    global_top = set(global_scores.head(TOP_GLOBAL).index)
    group_scores = hist.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
    group_scores = group_scores.sort_values(["county_level", "amount", "material_code"], ascending=[True, False, True])
    group_top = group_scores.groupby("county_level").head(TOP_GROUP).groupby("county_level")["material_code"].agg(set).to_dict()
    customer_county = hist.groupby("customer_id")["county_level"].agg(lambda x: x.mode().iat[0] if not x.mode().empty else "<unknown>").to_dict()
    group_scores = group_scores.rename(columns={"amount": "group_total_qty"})
    pair = pair.merge(group_scores, on=["county_level", "material_code"], how="left") if "county_level" in pair else pair

    # Add group identity to each customer via the observed dominant county.
    pair["county_level"] = pair["customer_id"].map(customer_county).fillna("<unknown>")
    pair = pair.drop(columns=[c for c in ["group_total_qty"] if c in pair.columns])
    group_lookup = group_scores.set_index(["county_level", "material_code"])["group_total_qty"]
    pair["group_log_qty"] = [np.log1p(group_lookup.get((customer_county.get(c, "<unknown>"), s), 0.0)) for c, s in zip(pair["customer_id"], pair["material_code"])]
    pair["global_log_qty"] = pair["material_code"].map(np.log1p(global_scores)).fillna(0.0)
    pair["is_history"] = 1
    pair["is_group_top"] = [int(s in group_top.get(customer_county.get(c, "<unknown>"), set())) for c, s in zip(pair["customer_id"], pair["material_code"])]
    pair["is_global_top"] = pair["material_code"].isin(global_top).astype("int8")

    # Restrict training/validation groups to customers with a future order, then add broad fallback candidates.
    customers = pd.DataFrame({"customer_id": sorted(active_customers)})
    customers["county_level"] = customers["customer_id"].map(customer_county).fillna("<unknown>")
    history_sets = pair.groupby("customer_id")["material_code"].agg(set).to_dict()
    extra_rows = []
    for cust_id, county in zip(customers["customer_id"], customers["county_level"]):
        known = history_sets.get(cust_id, set())
        candidates = (global_top | group_top.get(county, set())) - known
        for sku_code in candidates:
            extra_rows.append((cust_id, sku_code, county))
    if extra_rows:
        extra = pd.DataFrame(extra_rows, columns=["customer_id", "material_code", "county_level"])
        extra["last_date"] = cutoff
        extra["total_qty"] = 0.0
        extra["order_rows"] = 0
        extra["active_days"] = 0
        extra["age_days"] = 999
        extra["log_pair_qty"] = 0.0
        extra["log_pair_rows"] = 0.0
        extra["decay_score"] = 0.0
        for col in ["qty_28d", "qty_90d", "customer_total_qty", "customer_active_days", "customer_distinct_skus", "customer_qty_28d", "customer_qty_90d", "sku_total_qty", "sku_active_days", "sku_distinct_customers", "sku_qty_28d", "sku_qty_90d"]:
            extra[col] = 0.0
        extra = extra.merge(customer, on="customer_id", how="left", suffixes=("", "_c")).merge(sku_agg, on="material_code", how="left", suffixes=("", "_s"))
        # Restore the customer/SKU columns after the merges.
        for col in ["customer_total_qty", "customer_active_days", "customer_distinct_skus", "customer_qty_28d", "customer_qty_90d", "customer_log_qty"]:
            if f"{col}_c" in extra: extra[col] = extra.pop(f"{col}_c")
        for col in ["sku_total_qty", "sku_active_days", "sku_distinct_customers", "sku_qty_28d", "sku_qty_90d", "sku_log_qty"]:
            if f"{col}_s" in extra: extra[col] = extra.pop(f"{col}_s")
        extra["group_log_qty"] = [np.log1p(group_lookup.get((county, s), 0.0)) for county, s in zip(extra["county_level"], extra["material_code"])]
        extra["global_log_qty"] = extra["material_code"].map(np.log1p(global_scores)).fillna(0.0)
        extra["is_history"] = 0
        extra["is_group_top"] = [int(s in group_top.get(c, set())) for c, s in zip(extra["county_level"], extra["material_code"])]
        extra["is_global_top"] = extra["material_code"].isin(global_top).astype("int8")
        pair = pd.concat([pair, extra], ignore_index=True)

    pair = pair.loc[pair["customer_id"].isin(active_customers)].copy()
    pair["label"] = [int(s in actual.get(c, set())) for c, s in zip(pair["customer_id"], pair["material_code"])]
    pair = pair.sort_values(["customer_id", "label", "decay_score"], ascending=[True, False, False])
    return pair, actual


def evaluate(model: LGBMRanker, frame: pd.DataFrame, actual: dict[str, set[str]]) -> list[dict[str, float]]:
    frame = frame.copy()
    frame["model_score"] = model.predict(frame[FEATURES])
    frame = frame.sort_values(["customer_id", "model_score", "material_code"], ascending=[True, False, True])
    out = []
    for k in TOP_KS:
        pred = frame.groupby("customer_id").head(k).groupby("customer_id")["material_code"].agg(list).to_dict()
        values = []
        for customer, truth in actual.items():
            got = set(pred.get(customer, []))
            hits = len(got & truth)
            recall = hits / len(truth) if truth else 0
            precision = hits / k
            dcg = sum(1 / np.log2(i + 2) for i, sku in enumerate(pred.get(customer, [])) if sku in truth)
            ideal = sum(1 / np.log2(i + 2) for i in range(min(k, len(truth))))
            values.append((recall, precision, dcg / ideal if ideal else 0))
        arr = np.asarray(values)
        out.append({"k": k, "macro_recall": float(arr[:, 0].mean()), "macro_precision": float(arr[:, 1].mean()), "macro_ndcg": float(arr[:, 2].mean())})
    return out


def main() -> int:
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    daily = pd.read_csv(DAILY_PATH, dtype={"order_date": "string", "customer_id": "string", "material_code": "string", "amount": "float32", "order_rows": "int32"}, encoding="utf-8-sig")
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    coords = pd.read_csv(COORD_PATH, dtype={"customer_code": "string", "county_level": "string"})[["customer_code", "county_level"]].drop_duplicates("customer_code").rename(columns={"customer_code": "customer_id"})
    daily = daily.merge(coords, on="customer_id", how="left")
    daily["county_level"] = daily["county_level"].fillna("<unknown>")

    train_frames = []
    train_groups = []
    for cutoff in TRAIN_CUTOFFS:
        frame, _ = make_snapshot(daily, cutoff)
        train_frames.append(frame)
        train_groups.extend(frame.groupby("customer_id", sort=False).size().tolist())
    train = pd.concat(train_frames, ignore_index=True)
    valid, actual = make_snapshot(daily, VALID_CUTOFF)
    model = LGBMRanker(objective="lambdarank", metric="ndcg", ndcg_at=TOP_KS, n_estimators=180, learning_rate=0.05, num_leaves=31, min_child_samples=80, subsample=0.85, colsample_bytree=0.85, random_state=42, verbosity=-1)
    model.fit(train[FEATURES], train["label"], group=train_groups, eval_set=[(valid[FEATURES], valid["label"])], eval_group=[valid.groupby("customer_id", sort=False).size().tolist()], eval_at=list(TOP_KS), callbacks=[])
    results = evaluate(model, valid, actual)
    model.booster_.save_model(str(MODEL_DIR / "customer_sku_lambdarank.txt"))
    report = {"train_cutoffs": [x.strftime("%Y-%m-%d") for x in TRAIN_CUTOFFS], "validation_cutoff": VALID_CUTOFF.strftime("%Y-%m-%d"), "features": FEATURES, "train_rows": len(train), "validation_rows": len(valid), "results": results, "model": "LightGBM LambdaRank", "candidate_training_pool": "historical pairs union county top-30 union global top-30", "final_scoring_policy": "score all 276 SKUs to avoid candidate omission"}
    with (REPORT_DIR / "ranker_validation.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
