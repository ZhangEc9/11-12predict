"""Historical rolling backtest with the official sample->store->macro F1 aggregation.

This script reads only Jan-Oct cleaned history. It never reads the embedded Nov-Dec
answer or any holdout orders, so it is safe for model selection.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
TEMPLATE_PATH = ROOT / "TRAIN_01_10" / "submission.csv"
COORD_PATH = ROOT / "TRAIN_01_10" / "opt.customers_coordinates.csv"
REPORT_DIR = ROOT / "reports"


def choose_k(repeat_skus: int, mode: str, fixed_k: int) -> int:
    if mode == "fixed":
        return fixed_k
    if repeat_skus <= 1:
        return 3
    if repeat_skus <= 4:
        return 5
    if repeat_skus <= 10:
        return 7
    return 10


def metric(actual: set[str], predicted: set[str]) -> tuple[int, float, float, float]:
    hit = len(actual & predicted)
    precision = hit / len(predicted) if predicted else 0.0
    recall = hit / len(actual) if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return hit, precision, recall, f1


def scale(values: pd.Series) -> pd.Series:
    upper = float(values.quantile(0.99)) if len(values) else 1.0
    return (values / max(upper, 1e-9)).clip(0, 1)


def append_global_fallback(ranked: list[str], global_ranked: list[str]) -> list[str]:
    """Preserve the baseline's own ranking, then ensure enough SKUs for the requested K."""
    seen = set(ranked)
    return ranked + [sku for sku in global_ranked if sku not in seen]


def template_schedule(template: pd.DataFrame, target_start: pd.Timestamp, target_end: pd.Timestamp) -> pd.DataFrame:
    """Map submission day-of-month patterns to a historical target month.

    This uses only the submission key structure, not Nov-Dec answer labels.
    """
    template = template.copy()
    template["day"] = pd.to_datetime(template["recommend_date"], format="%Y%m%d").dt.day
    rows: list[tuple[str, pd.Timestamp]] = []
    for customer, days in template.groupby("customer_id")["day"]:
        for day in sorted(set(days)):
            try:
                date = target_start.replace(day=int(day))
            except ValueError:
                continue
            if target_start <= date <= target_end:
                rows.append((str(customer), date))
    return pd.DataFrame(rows, columns=["customer_id", "date"])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run leakage-safe rolling macro-F1 backtest on Jan-Oct history.")
    parser.add_argument("--schedule", choices=["future_order_days", "template_pattern"], default="future_order_days")
    parser.add_argument("--method", choices=["last_order", "history_top", "time_decay", "all"], default="all")
    parser.add_argument("--k-mode", choices=["dynamic", "fixed"], default="dynamic")
    parser.add_argument("--fixed-k", type=int, default=5)
    parser.add_argument("--fixed-k-grid", default="", help="Comma-separated fixed K values to evaluate in one run, e.g. 3,4,5,6,7.")
    parser.add_argument("--decay-days", type=float, default=30.0)
    parser.add_argument(
        "--decay-days-grid",
        default="",
        help="Comma-separated time-decay windows to evaluate in one run, e.g. 14,21,30,45,60. Requires --method time_decay.",
    )
    parser.add_argument(
        "--time-decay-strength",
        choices=["total_qty", "log_purchase_days"],
        default="total_qty",
        help="Customer-SKU preference strength before recency decay. log_purchase_days uses log(1 + distinct purchase days), not quantity.",
    )
    parser.add_argument("--cutoffs", default="2025-06-30,2025-07-31,2025-08-31,2025-09-30")
    parser.add_argument("--prefix", default="macro_backtest")
    args = parser.parse_args()

    started = time.perf_counter()
    print(f"[1/5] loading cleaned history: {DAILY_PATH}", flush=True)

    REPORT_DIR.mkdir(exist_ok=True)
    daily = pd.read_csv(
        DAILY_PATH,
        usecols=["order_date", "customer_id", "material_code", "amount"],
        dtype={"order_date": "string", "customer_id": "string", "material_code": "string", "amount": "float32"},
        encoding="utf-8-sig",
    )
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    coords = pd.read_csv(COORD_PATH, dtype={"customer_code": "string", "county_level": "string"})[["customer_code", "county_level"]].drop_duplicates("customer_code")
    daily = daily.merge(coords.rename(columns={"customer_code": "customer_id"}), on="customer_id", how="left")
    daily["county_level"] = daily["county_level"].fillna("<unknown>")
    template = pd.read_csv(TEMPLATE_PATH, usecols=["customer_id", "recommend_date"], dtype="string")
    cutoffs = pd.to_datetime([x.strip() for x in args.cutoffs.split(",") if x.strip()])
    methods = ["last_order", "history_top", "time_decay"] if args.method == "all" else [args.method]
    if args.fixed_k_grid:
        if args.k_mode != "fixed":
            raise ValueError("--fixed-k-grid requires --k-mode fixed")
        fixed_k_values = sorted({int(value.strip()) for value in args.fixed_k_grid.split(",") if value.strip()})
        if not fixed_k_values or any(value < 1 for value in fixed_k_values):
            raise ValueError("--fixed-k-grid must contain positive integers")
    else:
        fixed_k_values = [args.fixed_k]
    if args.decay_days_grid:
        if args.method != "time_decay":
            raise ValueError("--decay-days-grid requires --method time_decay so every result has a meaningful decay value")
        decay_days_values = sorted({float(value.strip()) for value in args.decay_days_grid.split(",") if value.strip()})
        if not decay_days_values or any(value <= 0 for value in decay_days_values):
            raise ValueError("--decay-days-grid must contain positive numbers")
    else:
        decay_days_values = [args.decay_days]
    if any(value <= 0 for value in decay_days_values):
        raise ValueError("--decay-days must be positive")
    print(
        f"[2/5] loaded {len(daily):,} daily rows; cutoffs={len(cutoffs)}; schedule={args.schedule}; "
        f"methods={','.join(methods)}; fixed_k_grid={fixed_k_values if args.k_mode == 'fixed' else 'n/a'}; "
        f"decay_days_grid={decay_days_values if args.method == 'time_decay' else 'n/a'}; "
        f"time_decay_strength={args.time_decay_strength if 'time_decay' in methods else 'n/a'}",
        flush=True,
    )

    sample_rows: list[dict] = []
    for cutoff_index, cutoff in enumerate(cutoffs, start=1):
        cutoff_started = time.perf_counter()
        print(f"[3/5] cutoff {cutoff_index}/{len(cutoffs)} {cutoff.date()} building history/schedule...", flush=True)
        target_start = cutoff + pd.Timedelta(days=1)
        target_end = cutoff + pd.offsets.MonthEnd(1)
        hist = daily.loc[daily["date"] <= cutoff].copy()
        future = daily.loc[(daily["date"] > cutoff) & (daily["date"] <= target_end)].copy()
        if args.schedule == "future_order_days":
            schedule = future[["customer_id", "date"]].drop_duplicates().sort_values(["customer_id", "date"])
        else:
            schedule = template_schedule(template, target_start, target_end)
        if schedule.empty:
            print(f"      cutoff {cutoff.date()} skipped: empty schedule", flush=True)
            continue
        print(f"      schedule rows={len(schedule):,}; historical rows={len(hist):,}; future rows={len(future):,}", flush=True)

        actual_map = future.groupby(["customer_id", "date"])["material_code"].agg(lambda x: set(x)).to_dict()
        pair = hist.groupby(["customer_id", "material_code"], as_index=False).agg(
            last_date=("date", "max"), total_qty=("amount", "sum"), active_days=("date", "nunique")
        )
        pair["age_days"] = (cutoff - pair["last_date"]).dt.days
        pair["repeat_sku"] = pair["active_days"] >= 2
        customer_history = {str(c): g for c, g in pair.groupby("customer_id", sort=False)}
        customer_county = hist.groupby("customer_id")["county_level"].agg(lambda x: x.mode().iat[0] if not x.mode().empty else "<unknown>").to_dict()
        global_scores = scale(hist.groupby("material_code")["amount"].sum())
        global_ranked = global_scores.sort_values(ascending=False).index.astype(str).tolist()
        group_scores = hist.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
        group_scores["score"] = group_scores.groupby("county_level")["amount"].transform(scale)
        county_score_maps = {str(county): frame.set_index("material_code")["score"] for county, frame in group_scores.groupby("county_level", sort=False)}

        # Ranking is invariant within a cutoff, so compute it once per customer instead of once per customer-date.
        schedule_customers = schedule["customer_id"].astype(str).unique()
        rankings: dict[str, dict[str, list[str]]] = {method: {} for method in methods}
        repeat_sku_counts: dict[str, int] = {}
        for customer in schedule_customers:
            history = customer_history.get(customer)
            if history is None or history.empty:
                repeat_sku_counts[customer] = 0
                for method in methods:
                    if method == "time_decay":
                        for decay_days in decay_days_values:
                            rankings[method][(customer, decay_days)] = global_ranked
                    else:
                        rankings[method][customer] = global_ranked
                continue
            repeat_sku_counts[customer] = int(history["repeat_sku"].sum())
            history_scores = history.set_index("material_code")
            if "last_order" in methods:
                ranked = history.sort_values(
                    ["last_date", "total_qty", "material_code"], ascending=[False, False, True]
                )["material_code"].astype(str).tolist()
                rankings["last_order"][customer] = append_global_fallback(ranked, global_ranked)
            if "history_top" in methods:
                ranked = history.sort_values(
                    ["total_qty", "last_date", "material_code"], ascending=[False, False, True]
                )["material_code"].astype(str).tolist()
                rankings["history_top"][customer] = append_global_fallback(ranked, global_ranked)
            if "time_decay" in methods:
                county = str(customer_county.get(customer, "<unknown>"))
                county_frame = county_score_maps.get(county, pd.Series(dtype=float))
                for decay_days in decay_days_values:
                    if args.time_decay_strength == "log_purchase_days":
                        strength = np.log1p(history_scores["active_days"])
                    else:
                        strength = history_scores["total_qty"]
                    scores = strength * np.exp(-history_scores["age_days"] / decay_days)
                    scores = scores / max(float(scores.max()), 1e-9)
                    scores = scores.add(0.08 * county_frame, fill_value=0.0)
                    scores = scores.add(0.10 * global_scores, fill_value=0.0)
                    rankings["time_decay"][(customer, decay_days)] = scores.sort_values(ascending=False).index.astype(str).tolist()

        total_schedule = len(schedule)
        progress_step = max(1, total_schedule // 20)
        for row_index, row in enumerate(schedule.itertuples(index=False), start=1):
            customer = str(row.customer_id)
            date = pd.Timestamp(row.date)
            repeat_skus = repeat_sku_counts[customer]
            k_values = fixed_k_values if args.k_mode == "fixed" else [choose_k(repeat_skus, args.k_mode, args.fixed_k)]
            actual = set(map(str, actual_map.get((customer, date), set())))
            for k in k_values:
                for method in methods:
                    method_decay_values = decay_days_values if method == "time_decay" else [np.nan]
                    for decay_days in method_decay_values:
                        ranked = rankings[method][(customer, decay_days)] if method == "time_decay" else rankings[method][customer]
                        predicted = set(ranked[:k])
                        hit, precision, recall, f1 = metric(actual, predicted)
                        sample_rows.append({
                            "cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": target_end.strftime("%Y-%m"), "method": method,
                            "k_mode": args.k_mode, "fixed_k": k if args.k_mode == "fixed" else pd.NA, "decay_days": decay_days,
                            "time_decay_strength": args.time_decay_strength if method == "time_decay" else pd.NA,
                            "customer_id": customer, "recommend_date": date.strftime("%Y-%m-%d"),
                            "repeat_skus": repeat_skus, "k": k, "actual_k": len(actual), "predicted_k": len(predicted),
                            "hit": hit, "precision": precision, "recall": recall, "f1": f1,
                        })
            if row_index == 1 or row_index % progress_step == 0 or row_index == total_schedule:
                pct = 100.0 * row_index / total_schedule
                elapsed = time.perf_counter() - cutoff_started
                rate = row_index / max(elapsed, 1e-9)
                print(f"      progress {row_index:,}/{total_schedule:,} ({pct:5.1f}%), {rate:,.0f} samples/s", flush=True)

        print(f"      cutoff {cutoff.date()} done in {time.perf_counter() - cutoff_started:.1f}s", flush=True)

    samples = pd.DataFrame(sample_rows)
    print(f"[4/5] aggregating {len(samples):,} sample metrics by store and cutoff...", flush=True)
    if samples.empty:
        raise RuntimeError("backtest produced no samples")
    store = samples.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "decay_days", "time_decay_strength", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    summary = store.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "decay_days", "time_decay_strength"],
        as_index=False,
        dropna=False,
    ).agg(
        stores=("customer_id", "nunique"), samples=("sample_count", "sum"), macro_precision=("store_precision", "mean"),
        macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"), mean_store_predicted_k=("mean_predicted_k", "mean"),
        mean_store_actual_k=("mean_actual_k", "mean"), mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    samples.to_csv(REPORT_DIR / f"{args.prefix}_samples.csv", index=False, encoding="utf-8-sig")
    store.to_csv(REPORT_DIR / f"{args.prefix}_store.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORT_DIR / f"{args.prefix}_summary.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "data_boundary": "only outputs/cleaned_orders_daily.csv, whose dates end 2025-10-31",
        "schedule": args.schedule,
        "methods": methods,
        "k_mode": args.k_mode, "fixed_k": args.fixed_k, "fixed_k_grid": fixed_k_values if args.k_mode == "fixed" else None,
        "decay_days": args.decay_days, "decay_days_grid": decay_days_values if args.method == "time_decay" else None,
        "time_decay_strength": args.time_decay_strength if "time_decay" in methods else None,
        "cutoffs": [x.strftime("%Y-%m-%d") for x in cutoffs],
        "aggregation": "sample metrics -> customer/store mean -> macro mean across stores",
        "caveat": "future_order_days is a positive-day replay: it evaluates SKU ranking only on dates with actual orders, not the separate task of predicting order dates.",
        "outputs": {"samples": f"reports/{args.prefix}_samples.csv", "store": f"reports/{args.prefix}_store.csv", "summary": f"reports/{args.prefix}_summary.csv"},
    }
    (REPORT_DIR / f"{args.prefix}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] reports written with prefix '{args.prefix}' in {time.perf_counter() - started:.1f}s", flush=True)
    print(summary.to_string(index=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
