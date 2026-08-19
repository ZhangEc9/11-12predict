"""Independent two-month model: one fixed-K=8 time-decay ranking for Nov-Dec.

This script mirrors the current two-month rule-backtest baseline.  It is kept
separate from the November near-horizon model so its logic can be compared and
frozen without changing that model.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "TRAIN_01_10"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
AS_OF = pd.Timestamp("2025-10-31")
DECAY_DAYS = 30.0
FIXED_K = 8
COUNTY_WEIGHT = 0.5
RECENT_DAYS = 28


def scale(values: pd.Series) -> pd.Series:
    upper = float(values.quantile(0.99)) if len(values) else 1.0
    return (values / max(upper, 1e-9)).clip(0, 1)


def append_global_fallback(ranked: list[str], global_ranked: list[str]) -> list[str]:
    seen = set(ranked)
    return ranked + [sku for sku in global_ranked if sku not in seen]


def main() -> int:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    template = pd.read_csv(TRAIN_DIR / "submission.csv", dtype="string")
    template["_date"] = pd.to_datetime(template["recommend_date"], format="%Y%m%d", errors="coerce")
    if template["_date"].isna().any() or not template["_date"].dt.month.isin([11, 12]).all():
        raise ValueError("submission template must contain valid November/December dates")
    daily = pd.read_csv(
        OUTPUT_DIR / "cleaned_orders_daily.csv", usecols=["order_date", "customer_id", "material_code", "amount"],
        dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig",
    )
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    daily = daily.loc[daily["date"] <= AS_OF].copy()
    coords = pd.read_csv(TRAIN_DIR / "opt.customers_coordinates.csv", dtype={"customer_code": "string", "county_level": "string"})
    county_by_customer = coords.drop_duplicates("customer_code").set_index("customer_code")["county_level"].fillna("<unknown>").astype(str).to_dict()
    daily["county_level"] = daily["customer_id"].map(county_by_customer).fillna("<unknown>")

    pair = daily.groupby(["customer_id", "material_code"], as_index=False).agg(last_date=("date", "max"), total_qty=("amount", "sum"))
    pair["age_days"] = (AS_OF - pair["last_date"]).dt.days
    customer_history = {str(customer): frame.set_index("material_code") for customer, frame in pair.groupby("customer_id", sort=False)}
    global_scores = scale(daily.groupby("material_code")["amount"].sum())
    global_ranked = global_scores.sort_values(ascending=False).index.astype(str).tolist()
    recent_scores = scale(daily.loc[daily["date"] > AS_OF - pd.Timedelta(days=RECENT_DAYS)].groupby("material_code")["amount"].sum())
    county_sales = daily.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
    county_sales["score"] = county_sales.groupby("county_level")["amount"].transform(scale)
    county_scores = {str(county): frame.set_index("material_code")["score"] for county, frame in county_sales.groupby("county_level", sort=False)}

    rankings: dict[str, list[str]] = {}
    for customer in template["customer_id"].astype(str).unique():
        history = customer_history.get(customer)
        county_score = county_scores.get(str(county_by_customer.get(customer, "<unknown>")), pd.Series(dtype=float))
        if history is None or history.empty:
            cold_score = county_score.mul(COUNTY_WEIGHT).add(recent_scores.mul(1.0 - COUNTY_WEIGHT), fill_value=0.0)
            rankings[customer] = append_global_fallback(cold_score.sort_values(ascending=False).index.astype(str).tolist(), global_ranked)
            continue
        personal = history["total_qty"] * np.exp(-history["age_days"] / DECAY_DAYS)
        personal /= max(float(personal.max()), 1e-9)
        scores = personal.add(0.08 * county_score, fill_value=0.0).add(0.10 * global_scores, fill_value=0.0)
        rankings[customer] = scores.sort_values(ascending=False).index.astype(str).tolist()

    output = template[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = ["|".join(rankings[str(customer)][:FIXED_K]) for customer in output["customer_id"]]
    output_path = OUTPUT_DIR / "submission_h12_time_decay_k8.csv"
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    report = {
        "model": "h12_time_decay_fixed_k8",
        "forecast_months": ["2025-11", "2025-12"], "as_of": AS_OF.strftime("%Y-%m-%d"),
        "fixed_k": FIXED_K, "decay_days": DECAY_DAYS,
        "cold_start": "0.5 county all-time heat + 0.5 recent-28-day global heat",
        "reference_two_month_mean_macro_f1": 0.2820187624693345,
        "rows": len(output), "output": str(output_path.relative_to(ROOT)),
    }
    (REPORT_DIR / "h12_time_decay_k8_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
