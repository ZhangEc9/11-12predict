"""Near-horizon experimental model: generate November 2025 recommendations only.

This is intentionally independent from the two-month and second-month models.
It starts from the fixed-K=8 family while testing K=5 cold starts and a
sparse-store fallback adapted from the December rule model.
"""

from __future__ import annotations

import argparse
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
COLD_START_K = 5
COLD_START_COUNTY_WEIGHT = 0.5
# Borrowed from the far-horizon rule component, not from its LightGBM model.
# Sparse stores retain a small personal pool and fill the ranking with a
# reliability-smoothed county/global fallback instead of treating every old
# SKU as equally reliable personal history.
LOW_FREQUENCY_ACTIVE_DAY_THRESHOLD = 8
LOW_FREQUENCY_PERSONAL_SLOTS = 6
LOW_FREQUENCY_FALLBACK_WEIGHT = 0.15
COUNTY_SMOOTHING = 100.0
FALLBACK_RECENT_GLOBAL_WEIGHT = 0.30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the November cold-start K=5 and low-frequency candidate.")
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_DIR / "submission_h1_cold5_lowfreq_november.csv",
        help="Experimental November submission; the frozen H1 CSV is never overwritten by default.",
    )
    parser.add_argument(
        "--confidence-output", type=Path, default=OUTPUT_DIR / "prediction_confidence_h1_cold5_lowfreq_november.csv",
    )
    parser.add_argument(
        "--report", type=Path, default=REPORT_DIR / "h1_cold5_lowfreq_november_report.json",
    )
    return parser.parse_args()


def scale(values: np.ndarray) -> np.ndarray:
    upper = np.quantile(values, 0.99) if len(values) else 1.0
    return np.clip(values / max(float(upper), 1e-9), 0, 1)


def main() -> int:
    args = parse_args()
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
        OUTPUT_DIR / "cleaned_orders_daily.csv", usecols=["order_date", "customer_id", "material_code", "amount"],
        dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig",
    )
    daily["order_date"] = pd.to_datetime(daily["order_date"], errors="coerce")
    if daily["order_date"].isna().any():
        raise ValueError("cleaned daily orders contain invalid order_date values")
    daily["county_level"] = daily["customer_id"].map(county_by_customer).fillna("<unknown>")
    customer_active_days = daily.groupby("customer_id")["order_date"].nunique().astype(int).to_dict()
    county_customer_counts = daily.groupby("county_level")["customer_id"].nunique().astype(int).to_dict()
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
    confidence_rows: list[tuple[str, str, float, str, bool, bool, int, int, int, float]] = []
    for customer_value, target in zip(november["customer_id"], november["_date"]):
        customer = str(customer_value)
        county_score = county_scores.get(str(county_by_customer.get(customer, "<unknown>")), np.zeros(len(sku_codes)))
        history = histories.get(customer)
        is_cold_start = history is None or not len(history[0])
        repeat_sku_count = 0 if is_cold_start else int(len(history[0]))
        active_day_count = int(customer_active_days.get(customer, 0))
        is_low_frequency = not is_cold_start and active_day_count <= LOW_FREQUENCY_ACTIVE_DAY_THRESHOLD
        if is_cold_start:
            scores = COLD_START_COUNTY_WEIGHT * county_score + (1.0 - COLD_START_COUNTY_WEIGHT) * recent_global_score
            scores = scores.astype(np.float64, copy=True) + 1e-9 * global_score
        else:
            item_index, qty, recency, _active_days, interval, return_qty = history
            target_age = recency + max((target - AS_OF).days, 0)
            repeat_signal = qty * np.exp(-target_age / DECAY_DAYS)
            repeat_signal /= max(float(repeat_signal.max()), 1e-9)
            cycle_signal = np.zeros_like(repeat_signal)
            has_cycle = interval > 0
            cycle_signal[has_cycle] = np.exp(-np.abs(target_age[has_cycle] - interval[has_cycle]) / np.maximum(interval[has_cycle], 7.0))
            return_penalty = return_qty / np.maximum(qty + return_qty, 1.0)
            personal_signal = 0.88 * repeat_signal + 0.16 * cycle_signal - 0.12 * return_penalty
            if is_low_frequency:
                county_size = county_customer_counts.get(str(county_by_customer.get(customer, "<unknown>")), 0)
                reliability = county_size / (county_size + COUNTY_SMOOTHING)
                global_fallback = (
                    (1.0 - FALLBACK_RECENT_GLOBAL_WEIGHT) * global_score
                    + FALLBACK_RECENT_GLOBAL_WEIGHT * recent_global_score
                )
                fallback = reliability * county_score + (1.0 - reliability) * global_fallback
                scores = LOW_FREQUENCY_FALLBACK_WEIGHT * fallback
                # The sparse-store rule from model 3 keeps only a small
                # personal pool; recommendations beyond it must earn their
                # place through county/global fallback rather than stale SKU
                # history.  Stable sorting keeps the SKU order deterministic.
                personal_order = np.argsort(-personal_signal, kind="stable")
                retained = personal_order[:LOW_FREQUENCY_PERSONAL_SLOTS]
                scores[item_index[retained]] += personal_signal[retained]
            else:
                scores = 0.10 * global_score + 0.08 * county_score + 0.04 * mandatory + 0.01 * is_new
                scores = scores.astype(np.float64, copy=True)
                scores[item_index] += personal_signal
        # Frozen November promotion adjustment from the scored fixed-K=8 submission model.
        scores += 0.06 * growth_score + 0.02 * mandatory
        if target.day <= 15:
            scores += 0.04 * growth_score
        order = np.argsort(-scores, kind="stable")
        recommendation_count = COLD_START_K if is_cold_start else FIXED_K
        chosen = order[:recommendation_count]
        recommendations.append("|".join(sku_codes[chosen]))
        margin = float(scores[chosen[-1]] - scores[order[recommendation_count]]) if len(order) > recommendation_count else 0.0
        confidence = 0.30 + 0.10 * min(np.log1p(repeat_sku_count), 4.0) + 0.30 * min(max(margin, 0.0), 0.5)
        if is_cold_start:
            confidence -= 0.08
        confidence = float(np.clip(confidence, 0.20, 0.85))
        level = "high" if confidence >= 0.62 else "medium" if confidence >= 0.43 else "low"
        confidence_rows.append((
            customer, target.strftime("%Y%m%d"), confidence, level, is_cold_start, is_low_frequency,
            active_day_count, repeat_sku_count, recommendation_count, margin,
        ))

    output = november[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = recommendations
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, encoding="utf-8-sig")
    confidence = pd.DataFrame(
        confidence_rows,
        columns=[
            "customer_id", "recommend_date", "confidence", "confidence_level", "is_cold_start", "is_low_frequency",
            "customer_active_days", "repeat_sku_count", "recommendation_count", "selected_margin",
        ],
    )
    confidence_path = args.confidence_output
    confidence_path.parent.mkdir(parents=True, exist_ok=True)
    confidence.to_csv(confidence_path, index=False, encoding="utf-8-sig")
    report = {
        "model": "h1_cold5_low_frequency_fallback_november",
        "forecast_month": "2025-11",
        "as_of": AS_OF.strftime("%Y-%m-%d"), "fixed_k": FIXED_K, "cold_start_k": COLD_START_K, "decay_days": DECAY_DAYS,
        "low_frequency_policy": {
            "definition": f"customer active order days <= {LOW_FREQUENCY_ACTIVE_DAY_THRESHOLD} and at least one historical SKU",
            "personal_slots": LOW_FREQUENCY_PERSONAL_SLOTS,
            "fallback_weight": LOW_FREQUENCY_FALLBACK_WEIGHT,
            "county_smoothing": COUNTY_SMOOTHING,
            "recent_global_weight": FALLBACK_RECENT_GLOBAL_WEIGHT,
            "source": "adapted sparse-store rule component from December model; not a transfer of far-horizon LightGBM",
        },
        "reference_diagnostic_macro_f1": 0.33124015088907366,
        "reference_note": "post-hoc November diagnostic only; not a tuning target",
        "rows": len(output),
        "confidence_definition": "ranking-confidence proxy from history depth and top-K score margin, not a purchase probability",
        "confidence_distribution": confidence["confidence_level"].value_counts().to_dict(),
        "output": str(output_path.relative_to(ROOT)), "confidence_output": str(confidence_path.relative_to(ROOT)),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
