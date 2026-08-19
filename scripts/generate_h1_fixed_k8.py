"""Frozen near-horizon model: generate November 2025 recommendations only.

This is intentionally independent from the two-month and second-month models.
It preserves the fixed-K=8 model family scored at macro F1=0.331240 for
November in reports/fixed_k8_diagnostic_month_summary.csv.
"""

from __future__ import annotations

import json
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


def scale(values: np.ndarray) -> np.ndarray:
    upper = np.quantile(values, 0.99) if len(values) else 1.0
    return np.clip(values / max(float(upper), 1e-9), 0, 1)


def main() -> int:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    template = pd.read_csv(TRAIN_DIR / "submission.csv", dtype="string")
    template["_date"] = pd.to_datetime(template["recommend_date"], format="%Y%m%d", errors="coerce")
    november = template.loc[template["_date"].dt.month.eq(11)].copy()
    if november.empty or november["_date"].isna().any():
        raise ValueError("submission template has no valid November recommendation rows")

    sku = pd.read_csv(FEATURE_DIR / "sku_features.csv", dtype={"material_code": "string"}, encoding="utf-8-sig")
    sku = sku.drop_duplicates("material_code").sort_values("material_code").reset_index(drop=True)
    sku_codes = sku["material_code"].astype(str).to_numpy()
    sku_index = {code: index for index, code in enumerate(sku_codes)}
    global_score = scale(sku["sku_total_qty"].to_numpy(dtype=float))
    recent_global_score = scale(sku["sku_qty_28d"].to_numpy(dtype=float))
    growth_raw = sku["sku_qty_28d"].to_numpy(dtype=float) / np.maximum(
        sku["sku_qty_56d"].to_numpy(dtype=float) - sku["sku_qty_28d"].to_numpy(dtype=float), 1.0
    )
    growth_score = scale(np.clip(growth_raw, 0, np.quantile(growth_raw, 0.99)))
    mandatory = pd.to_numeric(sku["is_mandatory"], errors="coerce").fillna(0).to_numpy(dtype=float)
    is_new = pd.to_numeric(sku["is_new"], errors="coerce").fillna(0).to_numpy(dtype=float)

    coords = pd.read_csv(
        TRAIN_DIR / "opt.customers_coordinates.csv", dtype={"customer_code": "string", "county_level": "string"}
    )
    county_by_customer = coords.drop_duplicates("customer_code").set_index("customer_code")["county_level"].fillna("<unknown>").to_dict()
    daily = pd.read_csv(
        OUTPUT_DIR / "cleaned_orders_daily.csv", usecols=["customer_id", "material_code", "amount"],
        dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig",
    )
    daily["county_level"] = daily["customer_id"].map(county_by_customer).fillna("<unknown>")
    county_scores: dict[str, np.ndarray] = {}
    for county, frame in daily.groupby("county_level", sort=False):
        amounts = frame.groupby("material_code")["amount"].sum()
        scores = np.zeros(len(sku_codes), dtype=np.float64)
        positions = [sku_index.get(str(code)) for code in amounts.index]
        valid = [(position, value) for position, value in zip(positions, amounts.to_numpy()) if position is not None]
        if valid:
            index, values = zip(*valid)
            scores[list(index)] = scale(np.asarray(values, dtype=float))
        county_scores[str(county)] = scores

    pair = pd.read_csv(
        FEATURE_DIR / "customer_sku_features.csv",
        usecols=["customer_id", "material_code", "total_qty", "recency_days", "active_days", "pair_avg_interval_days"],
        dtype={"customer_id": "string", "material_code": "string"}, encoding="utf-8-sig",
    )
    returns = pd.read_csv(
        OUTPUT_DIR / "returns_orders.csv", usecols=["customer_id", "material_code", "amount"],
        dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig",
    )
    returned = returns.assign(return_qty=returns["amount"].abs()).groupby(["customer_id", "material_code"])["return_qty"].sum()
    histories: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for customer, frame in pair.groupby("customer_id", sort=False):
        item_index = np.asarray([sku_index.get(str(code), -1) for code in frame["material_code"]], dtype=int)
        valid = item_index >= 0
        histories[str(customer)] = (
            item_index[valid], frame.loc[valid, "total_qty"].to_numpy(dtype=float),
            frame.loc[valid, "recency_days"].to_numpy(dtype=float), frame.loc[valid, "active_days"].to_numpy(dtype=float),
            frame.loc[valid, "pair_avg_interval_days"].to_numpy(dtype=float),
            np.asarray([returned.get((customer, code), 0.0) for code in frame.loc[valid, "material_code"]], dtype=float),
        )

    recommendations: list[str] = []
    for customer_value, target in zip(november["customer_id"], november["_date"]):
        customer = str(customer_value)
        county_score = county_scores.get(str(county_by_customer.get(customer, "<unknown>")), np.zeros(len(sku_codes)))
        history = histories.get(customer)
        if history is None or not len(history[0]):
            scores = COLD_START_COUNTY_WEIGHT * county_score + (1.0 - COLD_START_COUNTY_WEIGHT) * recent_global_score
            scores = scores.astype(np.float64, copy=True) + 1e-9 * global_score
        else:
            item_index, qty, recency, _active_days, interval, return_qty = history
            scores = 0.10 * global_score + 0.08 * county_score + 0.04 * mandatory + 0.01 * is_new
            scores = scores.astype(np.float64, copy=True)
            target_age = recency + max((target - AS_OF).days, 0)
            repeat_signal = qty * np.exp(-target_age / DECAY_DAYS)
            repeat_signal /= max(float(repeat_signal.max()), 1e-9)
            cycle_signal = np.zeros_like(repeat_signal)
            has_cycle = interval > 0
            cycle_signal[has_cycle] = np.exp(-np.abs(target_age[has_cycle] - interval[has_cycle]) / np.maximum(interval[has_cycle], 7.0))
            return_penalty = return_qty / np.maximum(qty + return_qty, 1.0)
            scores[item_index] += 0.88 * repeat_signal + 0.16 * cycle_signal - 0.12 * return_penalty
        # Frozen November promotion adjustment from the scored fixed-K=8 submission model.
        scores += 0.06 * growth_score + 0.02 * mandatory
        if target.day <= 15:
            scores += 0.04 * growth_score
        chosen = np.argsort(-scores, kind="stable")[:FIXED_K]
        recommendations.append("|".join(sku_codes[chosen]))

    output = november[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = recommendations
    output_path = OUTPUT_DIR / "submission_h1_fixed_k8_november.csv"
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    report = {
        "model": "h1_fixed_k8_frozen_november",
        "forecast_month": "2025-11",
        "as_of": AS_OF.strftime("%Y-%m-%d"), "fixed_k": FIXED_K, "decay_days": DECAY_DAYS,
        "reference_diagnostic_macro_f1": 0.33124015088907366,
        "reference_note": "post-hoc November diagnostic only; not a tuning target",
        "rows": len(output), "output": str(output_path.relative_to(ROOT)),
    }
    (REPORT_DIR / "h1_fixed_k8_november_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
