"""December-only (32--62 day) time-decay recommendation model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "TRAIN_01_10"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

# Frozen from the historical second-month (32--62-day) rolling backtest.
AS_OF = pd.Timestamp("2025-10-31")
FORECAST_MONTH = 12
DECAY_DAYS = 30.0
FIXED_K = 8
COUNTY_WEIGHT = 0.5
RECENT_DAYS = 28
PERSONAL_COUNTY_WEIGHT = 0.08
PERSONAL_GLOBAL_WEIGHT = 0.10
REFERENCE_MEAN_MACRO_F1 = 0.2979793455175759
REFERENCE_F1_STD = 0.0316025611534585
REFERENCE_CUTOFFS = ["2025-06-30", "2025-07-31", "2025-08-31"]


def scale(values: pd.Series) -> pd.Series:
    """Robustly scale one heat vector without letting one SKU dominate."""
    upper = float(values.quantile(0.99)) if len(values) else 1.0
    return (values / max(upper, 1e-9)).clip(0, 1)


def append_global_fallback(ranked: list[str], global_ranked: list[str]) -> list[str]:
    """Keep rank order and ensure at least FIXED_K candidates."""
    seen = set(ranked)
    return ranked + [sku for sku in global_ranked if sku not in seen]


def confidence_from_ranking(
    ranked_scores: pd.Series, repeat_sku_count: int, is_cold_start: bool
) -> tuple[float, str, float]:
    """Return a ranking-confidence proxy, not a purchase probability."""
    ordered = ranked_scores.sort_values(ascending=False)
    margin = float(ordered.iloc[FIXED_K - 1] - ordered.iloc[FIXED_K]) if len(ordered) > FIXED_K else 0.0
    confidence = 0.26 + 0.10 * min(np.log1p(repeat_sku_count), 4.0) + 0.30 * min(max(margin, 0.0), 0.5)
    confidence -= 0.06  # December is entirely 32+ days away at the cutoff.
    if is_cold_start:
        confidence -= 0.08
    confidence = float(np.clip(confidence, 0.15, 0.80))
    level = "high" if confidence >= 0.62 else "medium" if confidence >= 0.43 else "low"
    return confidence, level, margin


def main() -> int:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    template = pd.read_csv(TRAIN_DIR / "submission.csv", dtype="string")
    template["_date"] = pd.to_datetime(template["recommend_date"], format="%Y%m%d", errors="coerce")
    template = template.loc[template["_date"].dt.month.eq(FORECAST_MONTH)].copy()
    if template.empty or template["_date"].isna().any():
        raise ValueError("submission template must contain valid December recommendation rows")

    daily = pd.read_csv(
        OUTPUT_DIR / "cleaned_orders_daily.csv",
        usecols=["order_date", "customer_id", "material_code", "amount"],
        dtype={"customer_id": "string", "material_code": "string", "amount": "float32"},
        encoding="utf-8-sig",
    )
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    daily = daily.loc[daily["date"] <= AS_OF].copy()
    if daily.empty or daily["date"].max() != AS_OF:
        raise ValueError("cleaned daily history must end at 2025-10-31 for this frozen forecast")

    coords = pd.read_csv(
        TRAIN_DIR / "opt.customers_coordinates.csv", dtype={"customer_code": "string", "county_level": "string"}
    )
    county_by_customer = (
        coords.drop_duplicates("customer_code").set_index("customer_code")["county_level"].fillna("<unknown>").astype(str).to_dict()
    )
    daily["county_level"] = daily["customer_id"].map(county_by_customer).fillna("<unknown>")
    pair = daily.groupby(["customer_id", "material_code"], as_index=False).agg(
        last_date=("date", "max"), total_qty=("amount", "sum")
    )
    pair["age_days"] = (AS_OF - pair["last_date"]).dt.days
    customer_history = {str(customer): frame.set_index("material_code") for customer, frame in pair.groupby("customer_id", sort=False)}

    global_scores = scale(daily.groupby("material_code")["amount"].sum())
    global_ranked = global_scores.sort_values(ascending=False).index.astype(str).tolist()
    recent_scores = scale(
        daily.loc[daily["date"] > AS_OF - pd.Timedelta(days=RECENT_DAYS)].groupby("material_code")["amount"].sum()
    )
    county_sales = daily.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
    county_sales["score"] = county_sales.groupby("county_level")["amount"].transform(scale)
    county_scores = {str(county): frame.set_index("material_code")["score"] for county, frame in county_sales.groupby("county_level", sort=False)}

    rankings: dict[str, list[str]] = {}
    ranking_scores: dict[str, pd.Series] = {}
    is_cold_start: dict[str, bool] = {}
    repeat_sku_counts: dict[str, int] = {}
    for customer in template["customer_id"].astype(str).unique():
        history = customer_history.get(customer)
        county_score = county_scores.get(str(county_by_customer.get(customer, "<unknown>")), pd.Series(dtype=float))
        if history is None or history.empty:
            scores = county_score.mul(COUNTY_WEIGHT).add(recent_scores.mul(1.0 - COUNTY_WEIGHT), fill_value=0.0)
            scores = scores.add(0.001 * global_scores, fill_value=0.0)
            is_cold_start[customer], repeat_sku_counts[customer] = True, 0
        else:
            personal = history["total_qty"] * np.exp(-history["age_days"] / DECAY_DAYS)
            personal /= max(float(personal.max()), 1e-9)
            scores = personal.add(PERSONAL_COUNTY_WEIGHT * county_score, fill_value=0.0)
            scores = scores.add(PERSONAL_GLOBAL_WEIGHT * global_scores, fill_value=0.0)
            is_cold_start[customer], repeat_sku_counts[customer] = False, len(history)
        ranking_scores[customer] = scores
        rankings[customer] = append_global_fallback(scores.sort_values(ascending=False).index.astype(str).tolist(), global_ranked)

    output = template[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = ["|".join(rankings[str(customer)][:FIXED_K]) for customer in output["customer_id"]]
    if output["recommendations"].str.split("|").map(len).ne(FIXED_K).any():
        raise ValueError("every December recommendation must contain exactly the frozen fixed K")
    output_path = OUTPUT_DIR / "submission_h2_second_month.csv"
    output.to_csv(output_path, index=False, encoding="utf-8-sig")

    confidence_rows = []
    for customer, date in zip(output["customer_id"].astype(str), output["recommend_date"]):
        confidence, level, margin = confidence_from_ranking(ranking_scores[customer], repeat_sku_counts[customer], is_cold_start[customer])
        confidence_rows.append((customer, date, confidence, level, is_cold_start[customer], repeat_sku_counts[customer], FIXED_K, margin))
    confidence_frame = pd.DataFrame(
        confidence_rows,
        columns=["customer_id", "recommend_date", "confidence", "confidence_level", "is_cold_start", "repeat_sku_count", "recommendation_count", "selected_margin"],
    )
    confidence_path = OUTPUT_DIR / "prediction_confidence_h2_second_month.csv"
    confidence_frame.to_csv(confidence_path, index=False, encoding="utf-8-sig")

    report = {
        "model": "h2_second_month_time_decay_fixed_k8", "forecast_month": "2025-12", "as_of": AS_OF.strftime("%Y-%m-%d"),
        "forecast_horizon": "32-62 days", "method": "total purchase quantity x exp(-days since last purchase / 30), with county/global heat supplements",
        "fixed_k": FIXED_K, "decay_days": DECAY_DAYS,
        "cold_start": "0.5 county all-time heat + 0.5 recent-28-day global heat",
        "personal_history_supplement": {"county_weight": PERSONAL_COUNTY_WEIGHT, "global_weight": PERSONAL_GLOBAL_WEIGHT},
        "reference_backtest": {"cutoffs": REFERENCE_CUTOFFS, "mean_store_macro_f1": REFERENCE_MEAN_MACRO_F1, "std_across_cutoffs": REFERENCE_F1_STD},
        "confidence_definition": "ranking-confidence proxy from history depth and top-K score margin; reduced for 32-62-day horizon and cold starts, not a purchase probability",
        "year_end_factor": "No learned year-end uplift is applied: Jan-Oct history contains no comparable December labels or promotion/inventory fields. Treat year-end demand as an external uncertainty and review high-exposure SKUs against the business plan.",
        "rows": len(output), "customers": int(output["customer_id"].nunique()),
        "confidence_distribution": confidence_frame["confidence_level"].value_counts().to_dict(),
        "outputs": {"submission": str(output_path.relative_to(ROOT)), "confidence": str(confidence_path.relative_to(ROOT))},
    }
    report_path = REPORT_DIR / "h2_second_month_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
