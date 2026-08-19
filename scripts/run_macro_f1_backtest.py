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

# (cold_or_sparse_history, small_basket, medium_basket, large_basket)
BASKET_K_POLICIES: dict[str, tuple[int, int, int, int]] = {
    "conservative": (3, 4, 5, 8),
    "balanced": (4, 4, 6, 8),
    "generous": (5, 5, 6, 8),
}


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


def basket_segment(is_cold_start: bool, history_days: int, median_basket_size: float, min_history_days: int) -> str:
    if is_cold_start or history_days < min_history_days:
        return "cold_or_sparse"
    if median_basket_size <= 3:
        return "small_basket"
    if median_basket_size <= 5:
        return "medium_basket"
    return "large_basket"


def choose_basket_k(segment: str, policy: str) -> int:
    values = BASKET_K_POLICIES[policy]
    return values[{"cold_or_sparse": 0, "small_basket": 1, "medium_basket": 2, "large_basket": 3}[segment]]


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


def date_aware_rank(
    base_scores: pd.Series,
    history: pd.DataFrame,
    target_date: pd.Timestamp,
    top_n: int,
    customer_active_days: int,
    customer_weekend_days: int,
    cycle_weight: float,
    weekday_weight: float,
    weekend_weight: float,
) -> list[str]:
    """Apply date-specific cycle and weekday preferences to an already leakage-safe base score."""
    # Context is zero for non-history SKUs. Therefore, the exact Top-N must lie
    # in the original base Top-N or in the customer's historical SKU set; this
    # avoids sorting the full county/global catalogue for every target date.
    candidate_index = base_scores.nlargest(top_n).index.union(history.index)
    candidate_base_scores = base_scores.reindex(candidate_index).fillna(0.0)
    target_age = (target_date - history["last_date"]).dt.days.to_numpy(dtype=float)
    intervals = history["avg_interval_days"].to_numpy(dtype=float)
    cycle_signal = np.zeros(len(history), dtype=float)
    valid_cycle = (intervals > 0) & (target_age > 0)
    if valid_cycle.any():
        nearest_multiple = np.maximum(np.rint(target_age[valid_cycle] / intervals[valid_cycle]), 1.0)
        cycle_error = np.abs(target_age[valid_cycle] - nearest_multiple * intervals[valid_cycle])
        cycle_signal[valid_cycle] = np.exp(-cycle_error / np.maximum(intervals[valid_cycle], 7.0))

    active_days = history["active_days"].to_numpy(dtype=float)
    weekday_count = history[f"weekday_{target_date.dayofweek}_days"].to_numpy(dtype=float)
    weekday_share = (weekday_count + 1.0) / (active_days + 7.0)
    weekday_signal = np.clip((weekday_share - 1.0 / 7.0) * 7.0 / 6.0, 0.0, 1.0)

    weekend_signal = np.zeros(len(history), dtype=float)
    if target_date.dayofweek >= 5:
        pair_weekend_share = (history["weekend_days"].to_numpy(dtype=float) + 2.0) / (active_days + 7.0)
        customer_weekend_share = (customer_weekend_days + 2.0) / max(customer_active_days + 7.0, 1.0)
        weekend_signal = np.clip(pair_weekend_share - customer_weekend_share, 0.0, 1.0)

    context_scores = pd.Series(
        cycle_weight * cycle_signal + weekday_weight * weekday_signal + weekend_weight * weekend_signal,
        index=history.index,
    )
    scores = candidate_base_scores.add(context_scores, fill_value=0.0)
    return scores.sort_values(ascending=False).index.astype(str).tolist()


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
    parser.add_argument("--k-mode", choices=["dynamic", "fixed", "basket_dynamic"], default="dynamic")
    parser.add_argument("--fixed-k", type=int, default=5)
    parser.add_argument("--fixed-k-grid", default="", help="Comma-separated fixed K values to evaluate in one run, e.g. 3,4,5,6,7.")
    parser.add_argument("--basket-k-policy", choices=sorted(BASKET_K_POLICIES), default="balanced")
    parser.add_argument("--basket-k-policy-grid", default="", help="Comma-separated basket K policies to compare: conservative,balanced,generous.")
    parser.add_argument("--basket-min-history-days", type=int, default=3, help="Minimum historical order days before a customer's basket size is trusted.")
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
    parser.add_argument(
        "--cold-start-strategy",
        choices=["global_all_time", "county_all_time", "county_recent_global"],
        default="global_all_time",
        help="Fallback for customers with no order history before a cutoff.",
    )
    parser.add_argument(
        "--cold-start-strategy-grid",
        default="",
        help="Comma-separated cold-start strategies to compare in one run. Requires --method time_decay.",
    )
    parser.add_argument("--cold-start-recent-days", type=int, default=28, help="Lookback days for recent global heat in county_recent_global.")
    parser.add_argument("--cold-start-county-weight", type=float, default=0.5, help="County weight in county_recent_global; recent-global weight is 1 minus this value.")
    parser.add_argument("--low-frequency-percentile", type=float, default=0.25, help="Per-cutoff historical active-day percentile defining low-frequency customers.")
    parser.add_argument("--low-frequency-personal-weight", type=float, default=1.0, help="Personal time-decay weight for low-frequency customers; group heat receives 1 minus this value.")
    parser.add_argument("--low-frequency-personal-weight-grid", default="", help="Comma-separated low-frequency personal weights to compare, e.g. 0.25,0.5,0.75,1.0. Requires --method time_decay.")
    parser.add_argument("--time-context-mode", choices=["baseline", "cycle_weekday"], default="baseline")
    parser.add_argument("--time-context-mode-grid", default="", help="Comma-separated date-aware ranking modes to compare: baseline,cycle_weekday. Requires --method time_decay.")
    parser.add_argument("--cycle-weight", type=float, default=0.16, help="Cycle-match score weight in cycle_weekday mode.")
    parser.add_argument("--weekday-weight", type=float, default=0.08, help="Customer-SKU weekday-affinity score weight in cycle_weekday mode.")
    parser.add_argument("--weekend-weight", type=float, default=0.05, help="Customer-SKU weekend-preference score weight in cycle_weekday mode.")
    parser.add_argument("--horizon-months", type=int, default=2, help="Number of complete future calendar months to replay after each cutoff.")
    parser.add_argument("--cutoffs", default="2025-04-30,2025-05-31,2025-06-30,2025-07-31,2025-08-31")
    parser.add_argument("--prefix", default="macro_backtest")
    args = parser.parse_args()
    if args.horizon_months < 1:
        raise ValueError("--horizon-months must be positive")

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
    customer_county_lookup = coords.set_index("customer_code")["county_level"].fillna("<unknown>").astype(str).to_dict()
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
    if args.basket_k_policy_grid:
        if args.k_mode != "basket_dynamic":
            raise ValueError("--basket-k-policy-grid requires --k-mode basket_dynamic")
        basket_k_policies = list(dict.fromkeys(value.strip() for value in args.basket_k_policy_grid.split(",") if value.strip()))
        if not basket_k_policies or any(value not in BASKET_K_POLICIES for value in basket_k_policies):
            raise ValueError("--basket-k-policy-grid values must be conservative, balanced, or generous")
    else:
        basket_k_policies = [args.basket_k_policy]
    if args.basket_min_history_days < 1:
        raise ValueError("--basket-min-history-days must be positive")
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
    if args.cold_start_strategy_grid:
        if args.method != "time_decay":
            raise ValueError("--cold-start-strategy-grid requires --method time_decay")
        valid_strategies = {"global_all_time", "county_all_time", "county_recent_global"}
        cold_start_strategies = list(dict.fromkeys(value.strip() for value in args.cold_start_strategy_grid.split(",") if value.strip()))
        if not cold_start_strategies or any(value not in valid_strategies for value in cold_start_strategies):
            raise ValueError("--cold-start-strategy-grid values must be global_all_time, county_all_time, or county_recent_global")
    else:
        cold_start_strategies = [args.cold_start_strategy]
    if args.cold_start_recent_days < 1:
        raise ValueError("--cold-start-recent-days must be positive")
    if not 0.0 <= args.cold_start_county_weight <= 1.0:
        raise ValueError("--cold-start-county-weight must be between 0 and 1")
    if not 0.0 < args.low_frequency_percentile < 1.0:
        raise ValueError("--low-frequency-percentile must be between 0 and 1")
    if args.low_frequency_personal_weight_grid:
        if args.method != "time_decay":
            raise ValueError("--low-frequency-personal-weight-grid requires --method time_decay")
        low_frequency_personal_weights = sorted({float(value.strip()) for value in args.low_frequency_personal_weight_grid.split(",") if value.strip()})
        if not low_frequency_personal_weights or any(not 0.0 <= value <= 1.0 for value in low_frequency_personal_weights):
            raise ValueError("--low-frequency-personal-weight-grid must contain numbers between 0 and 1")
    else:
        low_frequency_personal_weights = [args.low_frequency_personal_weight]
    if any(not 0.0 <= value <= 1.0 for value in low_frequency_personal_weights):
        raise ValueError("--low-frequency-personal-weight must be between 0 and 1")
    if args.time_context_mode_grid:
        if args.method != "time_decay":
            raise ValueError("--time-context-mode-grid requires --method time_decay")
        valid_context_modes = {"baseline", "cycle_weekday"}
        time_context_modes = list(dict.fromkeys(value.strip() for value in args.time_context_mode_grid.split(",") if value.strip()))
        if not time_context_modes or any(value not in valid_context_modes for value in time_context_modes):
            raise ValueError("--time-context-mode-grid values must be baseline or cycle_weekday")
    else:
        time_context_modes = [args.time_context_mode]
    if any(value < 0 for value in (args.cycle_weight, args.weekday_weight, args.weekend_weight)):
        raise ValueError("time-context weights must be non-negative")
    print(
        f"[2/5] loaded {len(daily):,} daily rows; cutoffs={len(cutoffs)}; horizon_months={args.horizon_months}; schedule={args.schedule}; "
        f"methods={','.join(methods)}; fixed_k_grid={fixed_k_values if args.k_mode == 'fixed' else 'n/a'}; "
        f"basket_k_policies={basket_k_policies if args.k_mode == 'basket_dynamic' else 'n/a'}; "
        f"decay_days_grid={decay_days_values if args.method == 'time_decay' else 'n/a'}; "
        f"time_decay_strength={args.time_decay_strength if 'time_decay' in methods else 'n/a'}; "
        f"cold_start_strategies={cold_start_strategies if 'time_decay' in methods else 'n/a'}; "
        f"low_frequency_personal_weights={low_frequency_personal_weights if 'time_decay' in methods else 'n/a'}; "
        f"time_context_modes={time_context_modes if 'time_decay' in methods else 'n/a'}",
        flush=True,
    )

    sample_rows: list[dict] = []
    for cutoff_index, cutoff in enumerate(cutoffs, start=1):
        cutoff_started = time.perf_counter()
        print(f"[3/5] cutoff {cutoff_index}/{len(cutoffs)} {cutoff.date()} building history/schedule...", flush=True)
        target_start = cutoff + pd.Timedelta(days=1)
        target_end = cutoff + pd.offsets.MonthEnd(args.horizon_months)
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
        pair_dates = hist[["customer_id", "material_code", "date"]].drop_duplicates().sort_values(["customer_id", "material_code", "date"])
        pair_dates["gap_days"] = pair_dates.groupby(["customer_id", "material_code"])["date"].diff().dt.days
        pair_interval = pair_dates.groupby(["customer_id", "material_code"])["gap_days"].mean()
        pair["avg_interval_days"] = pair.set_index(["customer_id", "material_code"]).index.map(pair_interval).fillna(0.0)
        pair_weekday = hist.assign(_weekday=hist["date"].dt.dayofweek).groupby(["customer_id", "material_code", "_weekday"])["date"].nunique().unstack(fill_value=0)
        pair_weekday = pair_weekday.reindex(columns=range(7), fill_value=0).rename(columns=lambda day: f"weekday_{day}_days").reset_index()
        pair = pair.merge(pair_weekday, on=["customer_id", "material_code"], how="left")
        pair_weekend = hist.loc[hist["date"].dt.dayofweek.ge(5)].groupby(["customer_id", "material_code"])["date"].nunique()
        pair["weekend_days"] = pair.set_index(["customer_id", "material_code"]).index.map(pair_weekend).fillna(0.0)
        pair["age_days"] = (cutoff - pair["last_date"]).dt.days
        pair["repeat_sku"] = pair["active_days"] >= 2
        customer_history = {str(c): g for c, g in pair.groupby("customer_id", sort=False)}
        customer_baskets = hist.groupby(["customer_id", "date"])["material_code"].nunique().groupby("customer_id").agg(["size", "median"])
        basket_history_days_by_customer = customer_baskets["size"].astype(int).to_dict()
        basket_median_by_customer = customer_baskets["median"].astype(float).to_dict()
        customer_county = customer_county_lookup
        global_scores = scale(hist.groupby("material_code")["amount"].sum())
        global_ranked = global_scores.sort_values(ascending=False).index.astype(str).tolist()
        recent_hist = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=args.cold_start_recent_days)]
        recent_global_scores = scale(recent_hist.groupby("material_code")["amount"].sum())
        group_scores = hist.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
        group_scores["score"] = group_scores.groupby("county_level")["amount"].transform(scale)
        county_score_maps = {str(county): frame.set_index("material_code")["score"] for county, frame in group_scores.groupby("county_level", sort=False)}

        # Ranking is invariant within a cutoff, so compute it once per customer instead of once per customer-date.
        schedule_customers = schedule["customer_id"].astype(str).unique()
        customer_active_days = hist.groupby("customer_id")["date"].nunique().to_dict()
        customer_weekend_days = hist.loc[hist["date"].dt.dayofweek.ge(5)].groupby("customer_id")["date"].nunique().to_dict()
        observed_active_days = pd.Series([customer_active_days.get(customer) for customer in schedule_customers if customer in customer_history], dtype="float64")
        low_frequency_threshold = float(observed_active_days.quantile(args.low_frequency_percentile)) if not observed_active_days.empty else 0.0
        print(f"      low-frequency threshold={low_frequency_threshold:.2f} active days (p{args.low_frequency_percentile:g})", flush=True)
        rankings: dict[str, dict[str, list[str]]] = {method: {} for method in methods}
        repeat_sku_counts: dict[str, int] = {}
        cold_start_flags: dict[str, bool] = {}
        low_frequency_flags: dict[str, bool] = {}
        basket_segments: dict[str, str] = {}
        cold_rankings: dict[str, dict[str, list[str]]] = {strategy: {} for strategy in cold_start_strategies}
        base_score_maps: dict[tuple[str, float, float], pd.Series] = {}
        context_history: dict[str, pd.DataFrame] = {}
        for customer in schedule_customers:
            history = customer_history.get(customer)
            if history is None or history.empty:
                cold_start_flags[customer] = True
                low_frequency_flags[customer] = False
                basket_segments[customer] = basket_segment(True, 0, 0.0, args.basket_min_history_days)
                repeat_sku_counts[customer] = 0
                county = str(customer_county.get(customer, "<unknown>"))
                county_frame = county_score_maps.get(county, pd.Series(dtype=float))
                for strategy in cold_start_strategies:
                    if strategy == "county_all_time" and not county_frame.empty:
                        ranked = append_global_fallback(county_frame.sort_values(ascending=False).index.astype(str).tolist(), global_ranked)
                    elif strategy == "county_recent_global":
                        combined = county_frame.mul(args.cold_start_county_weight).add(
                            recent_global_scores.mul(1.0 - args.cold_start_county_weight), fill_value=0.0
                        )
                        ranked = append_global_fallback(combined.sort_values(ascending=False).index.astype(str).tolist(), global_ranked)
                    else:
                        ranked = global_ranked
                    cold_rankings[strategy][customer] = ranked
                for method in methods:
                    if method != "time_decay":
                        rankings[method][customer] = global_ranked
                continue
            cold_start_flags[customer] = False
            low_frequency_flags[customer] = customer_active_days.get(customer, 0) <= low_frequency_threshold
            basket_segments[customer] = basket_segment(
                False,
                int(basket_history_days_by_customer.get(customer, 0)),
                float(basket_median_by_customer.get(customer, 0.0)),
                args.basket_min_history_days,
            )
            repeat_sku_counts[customer] = int(history["repeat_sku"].sum())
            history_scores = history.set_index("material_code")
            context_history[customer] = history_scores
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
                    personal_scores = strength * np.exp(-history_scores["age_days"] / decay_days)
                    personal_scores = personal_scores / max(float(personal_scores.max()), 1e-9)
                    base_scores = personal_scores.add(0.08 * county_frame, fill_value=0.0)
                    base_scores = base_scores.add(0.10 * global_scores, fill_value=0.0)
                    group_scores = county_frame.mul(args.cold_start_county_weight).add(
                        recent_global_scores.mul(1.0 - args.cold_start_county_weight), fill_value=0.0
                    )
                    for personal_weight in low_frequency_personal_weights:
                        scores = (
                            base_scores.mul(personal_weight).add(group_scores.mul(1.0 - personal_weight), fill_value=0.0)
                            if low_frequency_flags[customer] else base_scores
                        )
                        base_score_maps[(customer, decay_days, personal_weight)] = scores
                        rankings["time_decay"][(customer, decay_days, personal_weight)] = scores.sort_values(ascending=False).index.astype(str).tolist()

        total_schedule = len(schedule)
        progress_step = max(1, total_schedule // 20)
        for row_index, row in enumerate(schedule.itertuples(index=False), start=1):
            customer = str(row.customer_id)
            date = pd.Timestamp(row.date)
            horizon_days = int((date - cutoff).days)
            horizon_bucket = "1-31" if horizon_days <= 31 else "32-62"
            repeat_skus = repeat_sku_counts[customer]
            if args.k_mode == "fixed":
                k_policy_values = [(pd.NA, k) for k in fixed_k_values]
            elif args.k_mode == "basket_dynamic":
                k_policy_values = [(policy, choose_basket_k(basket_segments[customer], policy)) for policy in basket_k_policies]
            else:
                k_policy_values = [(pd.NA, choose_k(repeat_skus, args.k_mode, args.fixed_k))]
            actual = set(map(str, actual_map.get((customer, date), set())))
            for basket_k_policy, k in k_policy_values:
                for method in methods:
                    method_decay_values = decay_days_values if method == "time_decay" else [np.nan]
                    for decay_days in method_decay_values:
                        strategy_values = cold_start_strategies if method == "time_decay" else [pd.NA]
                        for cold_start_strategy in strategy_values:
                            weight_values = low_frequency_personal_weights if method == "time_decay" else [np.nan]
                            for personal_weight in weight_values:
                                context_modes = time_context_modes if method == "time_decay" else ["baseline"]
                                for time_context_mode in context_modes:
                                    if method == "time_decay" and cold_start_flags[customer]:
                                        # No individual history exists, so date-aware signals cannot be calculated.
                                        ranked = cold_rankings[str(cold_start_strategy)][customer]
                                    elif method == "time_decay" and time_context_mode == "cycle_weekday":
                                        ranked = date_aware_rank(
                                            base_score_maps[(customer, decay_days, personal_weight)],
                                            context_history[customer],
                                            target_date=date,
                                            top_n=k,
                                            customer_active_days=int(customer_active_days.get(customer, 0)),
                                            customer_weekend_days=int(customer_weekend_days.get(customer, 0)),
                                            cycle_weight=args.cycle_weight,
                                            weekday_weight=args.weekday_weight,
                                            weekend_weight=args.weekend_weight,
                                        )
                                    else:
                                        ranked = rankings[method][(customer, decay_days, personal_weight)] if method == "time_decay" else rankings[method][customer]
                                    predicted = set(ranked[:k])
                                    hit, precision, recall, f1 = metric(actual, predicted)
                                    sample_rows.append({
                                        "cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": target_end.strftime("%Y-%m"), "method": method,
                                        "k_mode": args.k_mode, "fixed_k": k if args.k_mode == "fixed" else pd.NA, "decay_days": decay_days,
                                        "time_decay_strength": args.time_decay_strength if method == "time_decay" else pd.NA,
                                        "time_context_mode": time_context_mode,
                                        "cold_start_strategy": cold_start_strategy, "low_frequency_personal_weight": personal_weight,
                                        "low_frequency_threshold": low_frequency_threshold,
                                        "customer_id": customer, "recommend_date": date.strftime("%Y-%m-%d"),
                                        "horizon_days": horizon_days, "horizon_bucket": horizon_bucket,
                                        "is_cold_start": cold_start_flags[customer], "is_low_frequency": low_frequency_flags[customer], "repeat_skus": repeat_skus,
                                        "basket_k_policy": basket_k_policy, "basket_segment": basket_segments[customer],
                                        "basket_history_days": int(basket_history_days_by_customer.get(customer, 0)),
                                        "basket_median_size": float(basket_median_by_customer.get(customer, 0.0)),
                                        "k": k, "actual_k": len(actual), "predicted_k": len(predicted),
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
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    summary = store.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold"],
        as_index=False,
        dropna=False,
    ).agg(
        stores=("customer_id", "nunique"), samples=("sample_count", "sum"), macro_precision=("store_precision", "mean"),
        macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"), mean_store_predicted_k=("mean_predicted_k", "mean"),
        mean_store_actual_k=("mean_actual_k", "mean"), mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    # One directly comparable score across all historical replay months: first average
    # all eligible recommendation dates within each store, then macro-average stores.
    rolling_store = samples.groupby(
        ["method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    rolling_summary = rolling_store.groupby(
        ["method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight"],
        as_index=False,
        dropna=False,
    ).agg(
        stores=("customer_id", "nunique"), samples=("sample_count", "sum"), macro_precision=("store_precision", "mean"),
        macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"), mean_store_predicted_k=("mean_predicted_k", "mean"),
        mean_store_actual_k=("mean_actual_k", "mean"), mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    # For overlapping rolling windows, compare models by the equally weighted
    # macro-F1 of each cutoff instead of pooling samples from duplicated months.
    cutoff_mean_summary = summary.groupby(
        ["method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight"],
        as_index=False,
        dropna=False,
    ).agg(
        cutoffs=("cutoff", "nunique"), mean_macro_precision=("macro_precision", "mean"), mean_macro_recall=("macro_recall", "mean"),
        mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"), min_macro_f1=("macro_f1", "min"), max_macro_f1=("macro_f1", "max"),
        mean_store_zero_hit_rate=("mean_store_zero_hit_rate", "mean"),
    )
    horizon_store = samples.groupby(
        ["cutoff", "target_month", "horizon_bucket", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    horizon_summary = horizon_store.groupby(
        ["cutoff", "target_month", "horizon_bucket", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold"],
        as_index=False,
        dropna=False,
    ).agg(
        stores=("customer_id", "nunique"), samples=("sample_count", "sum"), macro_precision=("store_precision", "mean"),
        macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"), mean_store_predicted_k=("mean_predicted_k", "mean"),
        mean_store_actual_k=("mean_actual_k", "mean"), mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    rolling_horizon_store = samples.groupby(
        ["horizon_bucket", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    rolling_horizon_summary = rolling_horizon_store.groupby(
        ["horizon_bucket", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight"],
        as_index=False,
        dropna=False,
    ).agg(
        stores=("customer_id", "nunique"), samples=("sample_count", "sum"), macro_precision=("store_precision", "mean"),
        macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"), mean_store_predicted_k=("mean_predicted_k", "mean"),
        mean_store_actual_k=("mean_actual_k", "mean"), mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    cutoff_mean_horizon_summary = horizon_summary.groupby(
        ["horizon_bucket", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight"],
        as_index=False,
        dropna=False,
    ).agg(
        cutoffs=("cutoff", "nunique"), mean_macro_precision=("macro_precision", "mean"), mean_macro_recall=("macro_recall", "mean"),
        mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"), min_macro_f1=("macro_f1", "min"), max_macro_f1=("macro_f1", "max"),
        mean_store_zero_hit_rate=("mean_store_zero_hit_rate", "mean"),
    )
    cold_samples = samples.loc[samples["is_cold_start"]].copy()
    cold_start_store = cold_samples.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    cold_start_summary = cold_start_store.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold"],
        as_index=False,
        dropna=False,
    ).agg(
        cold_start_stores=("customer_id", "nunique"), cold_start_samples=("sample_count", "sum"),
        macro_precision=("store_precision", "mean"), macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"),
        mean_store_predicted_k=("mean_predicted_k", "mean"), mean_store_actual_k=("mean_actual_k", "mean"),
        mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    low_frequency_samples = samples.loc[samples["is_low_frequency"]].copy()
    low_frequency_store = low_frequency_samples.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold", "customer_id"],
        as_index=False,
        dropna=False,
    ).agg(
        sample_count=("f1", "size"), store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        mean_predicted_k=("predicted_k", "mean"), mean_actual_k=("actual_k", "mean"), zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    low_frequency_summary = low_frequency_store.groupby(
        ["cutoff", "target_month", "method", "k_mode", "fixed_k", "basket_k_policy", "decay_days", "time_decay_strength", "time_context_mode", "cold_start_strategy", "low_frequency_personal_weight", "low_frequency_threshold"],
        as_index=False,
        dropna=False,
    ).agg(
        low_frequency_stores=("customer_id", "nunique"), low_frequency_samples=("sample_count", "sum"),
        macro_precision=("store_precision", "mean"), macro_recall=("store_recall", "mean"), macro_f1=("store_f1", "mean"),
        mean_store_predicted_k=("mean_predicted_k", "mean"), mean_store_actual_k=("mean_actual_k", "mean"),
        mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
    )
    samples.to_csv(REPORT_DIR / f"{args.prefix}_samples.csv", index=False, encoding="utf-8-sig")
    store.to_csv(REPORT_DIR / f"{args.prefix}_store.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORT_DIR / f"{args.prefix}_summary.csv", index=False, encoding="utf-8-sig")
    rolling_summary.to_csv(REPORT_DIR / f"{args.prefix}_rolling_summary.csv", index=False, encoding="utf-8-sig")
    cutoff_mean_summary.to_csv(REPORT_DIR / f"{args.prefix}_cutoff_mean_summary.csv", index=False, encoding="utf-8-sig")
    horizon_summary.to_csv(REPORT_DIR / f"{args.prefix}_horizon_summary.csv", index=False, encoding="utf-8-sig")
    rolling_horizon_summary.to_csv(REPORT_DIR / f"{args.prefix}_rolling_horizon_summary.csv", index=False, encoding="utf-8-sig")
    cutoff_mean_horizon_summary.to_csv(REPORT_DIR / f"{args.prefix}_cutoff_mean_horizon_summary.csv", index=False, encoding="utf-8-sig")
    cold_start_store.to_csv(REPORT_DIR / f"{args.prefix}_cold_start_store.csv", index=False, encoding="utf-8-sig")
    cold_start_summary.to_csv(REPORT_DIR / f"{args.prefix}_cold_start_summary.csv", index=False, encoding="utf-8-sig")
    low_frequency_store.to_csv(REPORT_DIR / f"{args.prefix}_low_frequency_store.csv", index=False, encoding="utf-8-sig")
    low_frequency_summary.to_csv(REPORT_DIR / f"{args.prefix}_low_frequency_summary.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "data_boundary": "only outputs/cleaned_orders_daily.csv, whose dates end 2025-10-31",
        "schedule": args.schedule,
        "horizon_months": args.horizon_months,
        "methods": methods,
        "k_mode": args.k_mode, "fixed_k": args.fixed_k, "fixed_k_grid": fixed_k_values if args.k_mode == "fixed" else None,
        "basket_k_policies": basket_k_policies if args.k_mode == "basket_dynamic" else None,
        "basket_policy_definitions": {name: list(values) for name, values in BASKET_K_POLICIES.items()},
        "basket_min_history_days": args.basket_min_history_days,
        "decay_days": args.decay_days, "decay_days_grid": decay_days_values if args.method == "time_decay" else None,
        "time_decay_strength": args.time_decay_strength if "time_decay" in methods else None,
        "time_context_modes": time_context_modes if "time_decay" in methods else None,
        "time_context_weights": {
            "cycle": args.cycle_weight,
            "weekday": args.weekday_weight,
            "weekend": args.weekend_weight,
        } if "time_decay" in methods else None,
        "cold_start_strategies": cold_start_strategies if "time_decay" in methods else None,
        "cold_start_recent_days": args.cold_start_recent_days,
        "cold_start_county_weight": args.cold_start_county_weight,
        "low_frequency_percentile": args.low_frequency_percentile,
        "low_frequency_personal_weights": low_frequency_personal_weights if "time_decay" in methods else None,
        "cutoffs": [x.strftime("%Y-%m-%d") for x in cutoffs],
        "aggregation": "sample metrics -> customer/store mean -> macro mean across stores",
        "caveat": "future_order_days is a positive-day replay: it evaluates SKU ranking only on dates with actual orders, not the separate task of predicting order dates.",
        "outputs": {
            "samples": f"reports/{args.prefix}_samples.csv", "store": f"reports/{args.prefix}_store.csv", "summary": f"reports/{args.prefix}_summary.csv",
            "rolling_summary": f"reports/{args.prefix}_rolling_summary.csv",
            "cutoff_mean_summary": f"reports/{args.prefix}_cutoff_mean_summary.csv",
            "horizon_summary": f"reports/{args.prefix}_horizon_summary.csv",
            "rolling_horizon_summary": f"reports/{args.prefix}_rolling_horizon_summary.csv",
            "cutoff_mean_horizon_summary": f"reports/{args.prefix}_cutoff_mean_horizon_summary.csv",
            "cold_start_store": f"reports/{args.prefix}_cold_start_store.csv", "cold_start_summary": f"reports/{args.prefix}_cold_start_summary.csv",
            "low_frequency_store": f"reports/{args.prefix}_low_frequency_store.csv", "low_frequency_summary": f"reports/{args.prefix}_low_frequency_summary.csv",
        },
    }
    (REPORT_DIR / f"{args.prefix}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[5/5] reports written with prefix '{args.prefix}' in {time.perf_counter() - started:.1f}s", flush=True)
    print("\nPer-cutoff summary:")
    print(summary.to_string(index=False))
    print("\nAll-cutoff rolling summary (primary comparison):")
    print(rolling_summary.to_string(index=False))
    print("\nEqual-cutoff mean summary (primary comparison when windows overlap):")
    print(cutoff_mean_summary.to_string(index=False))
    print("\nAll-cutoff rolling horizon breakdown:")
    print(rolling_horizon_summary.to_string(index=False))
    print("\nEqual-cutoff mean horizon breakdown:")
    print(cutoff_mean_horizon_summary.to_string(index=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
