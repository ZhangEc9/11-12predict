"""Generate the 2025-11/12 recommendation submission from the validated baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "TRAIN_01_10"
FEATURE_DIR = ROOT / "outputs" / "features"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
AS_OF = pd.Timestamp("2025-10-31")
DECAY_DAYS = 30.0
FIXED_K = 8
COLD_START_COUNTY_WEIGHT = 0.5
# Keep one extra candidate so the confidence report can retain its score-margin diagnostic.
RANKED_TOP_N = FIXED_K + 1


def _scale(values: np.ndarray) -> np.ndarray:
    upper = np.quantile(values, 0.99) if len(values) else 1.0
    return np.clip(values / max(float(upper), 1e-9), 0, 1)


def main() -> int:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    template = pd.read_csv(TRAIN_DIR / "submission.csv", dtype="string")
    template["_date"] = pd.to_datetime(template["recommend_date"], format="%Y%m%d", errors="coerce")
    if template["_date"].isna().any():
        raise ValueError("submission template contains invalid recommend_date values")

    sku = pd.read_csv(FEATURE_DIR / "sku_features.csv", dtype={"material_code": "string"}, encoding="utf-8-sig")
    sku = sku.drop_duplicates("material_code").sort_values("material_code").reset_index(drop=True)
    sku_codes = sku["material_code"].astype(str).to_numpy()
    sku_index = {code: idx for idx, code in enumerate(sku_codes)}
    global_score = _scale(sku["sku_total_qty"].to_numpy(dtype=float))
    recent_global_score = _scale(sku["sku_qty_28d"].to_numpy(dtype=float))
    growth_raw = sku["sku_qty_28d"].to_numpy(dtype=float) / np.maximum(sku["sku_qty_56d"].to_numpy(dtype=float) - sku["sku_qty_28d"].to_numpy(dtype=float), 1.0)
    growth_score = _scale(np.clip(growth_raw, 0, np.quantile(growth_raw, 0.99)))
    mandatory = pd.to_numeric(sku["is_mandatory"], errors="coerce").fillna(0).to_numpy(dtype=float)
    is_new = pd.to_numeric(sku["is_new"], errors="coerce").fillna(0).to_numpy(dtype=float)

    coords = pd.read_csv(TRAIN_DIR / "opt.customers_coordinates.csv", dtype={"customer_code": "string", "county_level": "string"})
    county_by_customer = coords.drop_duplicates("customer_code").set_index("customer_code")["county_level"].fillna("<unknown>").to_dict()
    daily = pd.read_csv(OUTPUT_DIR / "cleaned_orders_daily.csv", usecols=["customer_id", "material_code", "amount"], dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig")
    daily["county_level"] = daily["customer_id"].map(county_by_customer).fillna("<unknown>")
    group_sales = daily.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
    county_scores: dict[str, np.ndarray] = {}
    for county, frame in group_sales.groupby("county_level", sort=False):
        arr = np.zeros(len(sku_codes), dtype=np.float32)
        indices = [sku_index.get(str(code)) for code in frame["material_code"]]
        valid = [(idx, value) for idx, value in zip(indices, frame["amount"]) if idx is not None]
        if valid:
            loc, values = zip(*valid)
            arr[list(loc)] = _scale(np.asarray(values, dtype=float))
        county_scores[str(county)] = arr

    pair_cols = ["customer_id", "material_code", "total_qty", "recency_days", "active_days", "pair_avg_interval_days"]
    pair = pd.read_csv(FEATURE_DIR / "customer_sku_features.csv", usecols=pair_cols, dtype={"customer_id": "string", "material_code": "string"}, encoding="utf-8-sig")
    returns = pd.read_csv(OUTPUT_DIR / "returns_orders.csv", usecols=["customer_id", "material_code", "amount"], dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig")
    return_qty = returns.assign(return_qty=returns["amount"].abs()).groupby(["customer_id", "material_code"])["return_qty"].sum()
    pair["return_qty"] = [return_qty.get((c, s), 0.0) for c, s in zip(pair["customer_id"], pair["material_code"])]
    histories: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for customer, frame in pair.groupby("customer_id", sort=False):
        idx = np.asarray([sku_index.get(str(code), -1) for code in frame["material_code"]], dtype=int)
        valid = idx >= 0
        histories[str(customer)] = (
            idx[valid], frame.loc[valid, "total_qty"].to_numpy(dtype=float), frame.loc[valid, "recency_days"].to_numpy(dtype=float),
            frame.loc[valid, "active_days"].to_numpy(dtype=float), frame.loc[valid, "pair_avg_interval_days"].to_numpy(dtype=float),
        )
        # Return penalties are sparse; append them to a sixth array only when present.
        histories[str(customer)] = histories[str(customer)] + (frame.loc[valid, "return_qty"].to_numpy(dtype=float),)

    recommendation_rows = []
    confidence_rows = []
    for customer_value, target in zip(template["customer_id"], template["_date"]):
        customer = str(customer_value)
        days_ahead = max((target - AS_OF).days, 0)
        history = histories.get(customer)
        is_cold_start = history is None or not len(history[0])
        county_score = county_scores.get(str(county_by_customer.get(customer, "<unknown>")), np.zeros(len(sku_codes)))
        if is_cold_start:
            # Match the rolling-backtest winner: county cumulative heat plus recent global heat.
            # The tiny total-global term is only a deterministic fallback when both inputs are zero.
            scores = COLD_START_COUNTY_WEIGHT * county_score + (1.0 - COLD_START_COUNTY_WEIGHT) * recent_global_score
            scores = scores.astype(np.float64, copy=True) + 1e-9 * global_score
        else:
            scores = 0.10 * global_score + 0.04 * mandatory + 0.01 * is_new
            scores = scores.astype(np.float64, copy=True)
            scores += 0.08 * county_score
        active_history = 0
        if not is_cold_start:
            idx, qty, recency, active_days, interval, returned = history
            target_age = recency + days_ahead
            repeat_signal = qty * np.exp(-target_age / DECAY_DAYS)
            repeat_signal /= max(float(repeat_signal.max()), 1e-9)
            cycle_signal = np.zeros_like(repeat_signal)
            has_cycle = interval > 0
            cycle_signal[has_cycle] = np.exp(-np.abs(target_age[has_cycle] - interval[has_cycle]) / np.maximum(interval[has_cycle], 7.0))
            return_penalty = returned / np.maximum(qty + returned, 1.0)
            scores[idx] += 0.88 * repeat_signal + 0.16 * cycle_signal - 0.12 * return_penalty
            active_history = int((active_days >= 2).sum())

        # Event layers are intentionally small because no 2024 event history is available.
        if target.month == 11:
            scores += 0.06 * growth_score + 0.02 * mandatory
            if target.day <= 15:
                scores += 0.04 * growth_score
        elif target.month == 12:
            scores += 0.05 * global_score + 0.04 * mandatory + 0.03 * growth_score
            if target.day >= 15:
                scores += 0.03 * global_score

        order = np.argsort(-scores, kind="stable")[:RANKED_TOP_N]
        recommendation_count = FIXED_K
        selected_order = order[:recommendation_count]
        recommendations = "|".join(sku_codes[selected_order])
        recommendation_rows.append(recommendations)
        margin = float(scores[selected_order[-1]] - scores[order[recommendation_count]]) if len(order) > recommendation_count else 0.0
        confidence = float(np.clip(0.30 + 0.10 * min(np.log1p(active_history), 4) + 0.30 * min(max(margin, 0), 0.5) - (0.06 if days_ahead > 40 else 0), 0.20, 0.85))
        level = "high" if confidence >= 0.62 else "medium" if confidence >= 0.43 else "low"
        confidence_rows.append((customer, target.strftime("%Y%m%d"), confidence, level, is_cold_start, active_history, recommendation_count, margin))

    output = template[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = recommendation_rows
    if len(output) != len(template) or not output[["customer_id", "recommend_date"]].equals(template[["customer_id", "recommend_date"]]):
        raise ValueError("submission key order changed")
    output.to_csv(OUTPUT_DIR / "submission.csv", index=False, encoding="utf-8-sig")
    confidence = pd.DataFrame(confidence_rows, columns=["customer_id", "recommend_date", "confidence", "confidence_level", "is_cold_start", "repeat_sku_count", "recommendation_count", "selected_margin"])
    confidence.to_csv(OUTPUT_DIR / "prediction_confidence.csv", index=False, encoding="utf-8-sig")
    report = {
        "method": "time-decay customer repeat ranking with county/global fallback and restrained event adjustments",
        "as_of": AS_OF.strftime("%Y-%m-%d"), "fixed_k": FIXED_K, "decay_days": DECAY_DAYS,
        "cold_start_fallback": {
            "strategy": "county_recent_global",
            "county_all_time_weight": COLD_START_COUNTY_WEIGHT,
            "recent_global_days": 28,
            "recent_global_weight": 1.0 - COLD_START_COUNTY_WEIGHT,
        },
        "rows": len(output), "customers": int(output["customer_id"].nunique()),
        "cold_start_rows": int(confidence["is_cold_start"].sum()),
        "months": output["recommend_date"].str[:6].value_counts().sort_index().to_dict(),
        "confidence_distribution": confidence["confidence_level"].value_counts().to_dict(),
        "recommendation_count_distribution": confidence["recommendation_count"].value_counts().sort_index().to_dict(),
        "event_adjustments": {"november": "growth and mandatory-SKU boost, with extra boost through Nov 15", "december": "global heat, mandatory SKU and growth boost, with extra boost after Dec 15"},
        "uncertainty": "No 2024 November/December data or explicit promotion/inventory variables; event adjustments are scenario assumptions rather than learned seasonal effects.",
        "outputs": {"submission": "outputs/submission.csv", "confidence": "outputs/prediction_confidence.csv"},
    }
    with (REPORT_DIR / "forecast_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
