"""Far-horizon (32--62 day) enriched time-decay baseline.

Use ``--mode backtest`` to select a segment-weight profile only from historical
second-month windows.  Use ``--mode forecast`` only after selecting the profile
and parameters from that report.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
TEMPLATE_PATH = ROOT / "TRAIN_01_10" / "submission.csv"
COORD_PATH = ROOT / "TRAIN_01_10" / "opt.customers_coordinates.csv"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"

# Each tuple is (personal recurrence, renewal, county heat, global heat, calendar).
# A profile supplies different weights by historical customer-frequency segment.
PROFILES = {
    "baseline": {
        "high": (1.00, 0.00, 0.08, 0.10, 0.00), "mid": (1.00, 0.00, 0.08, 0.10, 0.00),
        "low": (0.70, 0.00, 0.20, 0.20, 0.00), "cold": (0.00, 0.00, 0.50, 0.50, 0.00),
    },
    "renewal_light": {
        "high": (0.78, 0.16, 0.06, 0.08, 0.04), "mid": (0.66, 0.14, 0.12, 0.12, 0.03),
        "low": (0.46, 0.07, 0.24, 0.23, 0.01), "cold": (0.00, 0.00, 0.50, 0.50, 0.00),
    },
    "renewal_balanced": {
        "high": (0.66, 0.25, 0.05, 0.07, 0.07), "mid": (0.56, 0.22, 0.12, 0.12, 0.05),
        "low": (0.34, 0.12, 0.27, 0.25, 0.02), "cold": (0.00, 0.00, 0.50, 0.50, 0.00),
    },
}


def scale(values: pd.Series) -> pd.Series:
    upper = float(values.quantile(0.99)) if len(values) else 1.0
    return (values / max(upper, 1e-9)).clip(0, 1)


def split_csv(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def f1(actual: set[str], predicted: set[str]) -> tuple[float, float, float]:
    hit = len(actual & predicted)
    precision = hit / len(predicted) if predicted else 0.0
    recall = hit / len(actual) if actual else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def make_state(daily: pd.DataFrame, cutoff: pd.Timestamp) -> dict[str, object]:
    hist = daily.loc[daily["date"] <= cutoff].copy()
    all_global = scale(hist.groupby("material_code")["amount"].sum())
    recent = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=56)]
    recent_global = scale(recent.groupby("material_code")["amount"].sum())
    global_heat = 0.5 * all_global.add(recent_global, fill_value=0.0)
    county_all = hist.groupby(["county_level", "material_code"])["amount"].sum().reset_index(name="amount")
    county_all["all_heat"] = county_all.groupby("county_level")["amount"].transform(scale)
    county_recent = recent.groupby(["county_level", "material_code"])["amount"].sum().reset_index(name="recent_amount")
    county = county_all.merge(county_recent, on=["county_level", "material_code"], how="outer").fillna(0.0)
    county["recent_heat"] = county.groupby("county_level")["recent_amount"].transform(scale)
    county["heat"] = 0.5 * county["all_heat"] + 0.5 * county["recent_heat"]
    county_heat = {str(k): g.set_index("material_code")["heat"] for k, g in county.groupby("county_level", sort=False)}

    pair = hist.groupby(["customer_id", "material_code"], as_index=False).agg(
        last_date=("date", "max"), total_qty=("amount", "sum"), active_days=("date", "nunique")
    )
    dates = hist[["customer_id", "material_code", "date"]].drop_duplicates().sort_values(["customer_id", "material_code", "date"])
    dates["gap"] = dates.groupby(["customer_id", "material_code"])["date"].diff().dt.days
    gaps = dates.groupby(["customer_id", "material_code"])["gap"].agg(avg_interval="mean", std_interval="std", gap_count="count")
    pair = pair.join(gaps, on=["customer_id", "material_code"])
    weekday = dates.assign(day=dates["date"].dt.dayofweek).groupby(["customer_id", "material_code", "day"]).size().unstack(fill_value=0)
    weekday.columns = [f"wd_{int(day)}" for day in weekday.columns]
    pair = pair.join(weekday, on=["customer_id", "material_code"]).fillna({f"wd_{day}": 0.0 for day in range(7)})
    histories = {str(c): g.set_index("material_code") for c, g in pair.groupby("customer_id", sort=False)}
    customer_days = pair.groupby("customer_id")["active_days"].max()
    q25, q75 = customer_days.quantile([0.25, 0.75]).tolist() if len(customer_days) else (0.0, 0.0)
    return {"cutoff": cutoff, "histories": histories, "global_heat": global_heat, "county_heat": county_heat, "q25": q25, "q75": q75}


def segment(history: pd.DataFrame | None, state: dict[str, object]) -> str:
    if history is None or history.empty:
        return "cold"
    days = float(history["active_days"].max())
    if days <= float(state["q25"]):
        return "low"
    return "mid" if days <= float(state["q75"]) else "high"


def rank_customer(customer: str, target: pd.Timestamp, county: str, state: dict[str, object], profile: str, decay_days: float) -> tuple[list[str], str]:
    history = state["histories"].get(customer)  # type: ignore[index]
    seg = segment(history, state)
    personal_w, renewal_w, county_w, global_w, calendar_w = PROFILES[profile][seg]
    global_heat: pd.Series = state["global_heat"]  # type: ignore[assignment]
    county_heat: pd.Series = state["county_heat"].get(county, pd.Series(dtype=float))  # type: ignore[index]
    scores = global_w * global_heat.add(county_w * county_heat, fill_value=0.0)
    if history is None or history.empty:
        return scores.sort_values(ascending=False).index.astype(str).tolist(), seg

    age = (target - history["last_date"]).dt.days.clip(lower=0).to_numpy(dtype=float)
    personal = history["total_qty"].to_numpy(dtype=float) * np.exp(-age / decay_days)
    personal /= max(float(personal.max()), 1e-9)

    interval = history["avg_interval"].to_numpy(dtype=float)
    gap_count = history["gap_count"].to_numpy(dtype=float)
    interval_std = history["std_interval"].fillna(0.0).to_numpy(dtype=float)
    valid = (interval >= 3.0) & (gap_count >= 2.0)
    renewal = np.zeros(len(history), dtype=float)
    nearest = np.maximum(np.rint(age[valid] / interval[valid]), 1.0) * interval[valid]
    tolerance = np.maximum.reduce([interval[valid] * 0.25, interval_std[valid] * 1.25, np.full(valid.sum(), 5.0)])
    stability = np.exp(-np.minimum(interval_std[valid] / np.maximum(interval[valid], 1.0), 3.0)) * np.minimum(gap_count[valid] / 3.0, 1.0)
    renewal[valid] = np.exp(-np.abs(age[valid] - nearest) / tolerance) * stability

    calendar = np.zeros(len(history), dtype=float)
    stable_calendar = history["active_days"].to_numpy(dtype=float) >= 4.0
    weekday_count = history[f"wd_{target.dayofweek}"].to_numpy(dtype=float)
    weekday_share = (weekday_count + 1.0) / (history["active_days"].to_numpy(dtype=float) + 7.0)
    calendar[stable_calendar] = np.clip((weekday_share[stable_calendar] - 1 / 7) * 7 / 6, 0.0, 1.0)

    add = pd.Series(personal_w * personal + renewal_w * renewal + calendar_w * calendar, index=history.index)
    scores = scores.add(add, fill_value=0.0)
    return scores.sort_values(ascending=False).index.astype(str).tolist(), seg


def score_cutoff(daily: pd.DataFrame, county_by_customer: dict[str, str], cutoff: pd.Timestamp, profile: str, decay_days: float, ks: list[int]) -> list[dict[str, object]]:
    state = make_state(daily, cutoff)
    first_month_end = cutoff + pd.offsets.MonthEnd(1)
    second_month_end = cutoff + pd.offsets.MonthEnd(2)
    future = daily.loc[(daily["date"] > first_month_end) & (daily["date"] <= second_month_end)]
    actual = future.groupby(["customer_id", "date"])["material_code"].agg(lambda x: set(map(str, x))).to_dict()
    accum: dict[int, dict[str, list[tuple[str, float, float, float]]]] = {k: defaultdict(list) for k in ks}
    for (customer_value, date), truth in actual.items():
        customer = str(customer_value)
        ranked, seg = rank_customer(customer, date, str(county_by_customer.get(customer, "<unknown>")), state, profile, decay_days)
        for k in ks:
            precision, recall, score = f1(truth, set(ranked[:k]))
            accum[k][seg].append((customer, precision, recall, score))
    rows: list[dict[str, object]] = []
    for k, by_seg in accum.items():
        combined = [item for values in by_seg.values() for item in values]
        for seg, values in list(by_seg.items()) + [("all", combined)]:
            sample = pd.DataFrame(values, columns=["customer_id", "precision", "recall", "f1"])
            store = sample.groupby("customer_id", as_index=False)[["precision", "recall", "f1"]].mean()
            rows.append({"cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": second_month_end.strftime("%Y-%m"), "profile": profile, "decay_days": decay_days, "fixed_k": k, "segment": seg, "stores": len(store), "samples": len(sample), "macro_precision": store.precision.mean(), "macro_recall": store.recall.mean(), "macro_f1": store.f1.mean()})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Enriched far-horizon time-decay baseline.")
    parser.add_argument("--mode", choices=["backtest", "forecast"], required=True)
    parser.add_argument("--cutoffs", default="2025-06-30,2025-07-31,2025-08-31")
    parser.add_argument("--profiles", default="baseline,renewal_light,renewal_balanced")
    parser.add_argument("--decay-grid", default="30,45,60")
    parser.add_argument("--fixed-k-grid", default="7,8,9")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="renewal_balanced")
    parser.add_argument("--decay-days", type=float, default=45.0)
    parser.add_argument("--fixed-k", type=int, default=8)
    parser.add_argument("--prefix", default="h2_enriched")
    args = parser.parse_args()
    daily = pd.read_csv(DAILY_PATH, dtype={"customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig")
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    coords = pd.read_csv(COORD_PATH, dtype={"customer_code": "string", "county_level": "string"})
    county_by_customer = coords.drop_duplicates("customer_code").set_index("customer_code")["county_level"].fillna("<unknown>").astype(str).to_dict()
    daily["county_level"] = daily["customer_id"].map(county_by_customer).fillna("<unknown>")

    if args.mode == "backtest":
        rows: list[dict[str, object]] = []
        for cutoff in pd.to_datetime(split_csv(args.cutoffs, str)):
            for profile in split_csv(args.profiles, str):
                if profile not in PROFILES:
                    raise ValueError(f"unknown profile: {profile}")
                for decay in split_csv(args.decay_grid, float):
                    rows.extend(score_cutoff(daily, county_by_customer, cutoff, profile, decay, split_csv(args.fixed_k_grid, int)))
        detail = pd.DataFrame(rows)
        detail.to_csv(REPORT_DIR / f"{args.prefix}_detail.csv", index=False, encoding="utf-8-sig")
        summary = detail.groupby(["profile", "decay_days", "fixed_k", "segment"], as_index=False).agg(cutoffs=("cutoff", "nunique"), mean_macro_f1=("macro_f1", "mean"), std_macro_f1=("macro_f1", "std"), min_macro_f1=("macro_f1", "min"), samples=("samples", "sum")).sort_values("mean_macro_f1", ascending=False)
        summary.to_csv(REPORT_DIR / f"{args.prefix}_summary.csv", index=False, encoding="utf-8-sig")
        print(summary.to_string(index=False))
        return 0

    cutoff = pd.Timestamp("2025-10-31")
    state = make_state(daily, cutoff)
    template = pd.read_csv(TEMPLATE_PATH, dtype="string")
    dates = pd.to_datetime(template["recommend_date"], format="%Y%m%d", errors="coerce")
    template = template.loc[dates.dt.month.eq(12)].copy()
    output = template[["customer_id", "recommend_date"]].copy()
    output["recommendations"] = ["|".join(rank_customer(str(c), pd.Timestamp(d), str(county_by_customer.get(str(c), "<unknown>")), state, args.profile, args.decay_days)[0][:args.fixed_k]) for c, d in zip(template["customer_id"], pd.to_datetime(template["recommend_date"], format="%Y%m%d"))]
    path = OUTPUT_DIR / "submission_h2_enriched_second_month.csv"
    output.to_csv(path, index=False, encoding="utf-8-sig")
    print(json.dumps({"output": str(path.relative_to(ROOT)), "profile": args.profile, "decay_days": args.decay_days, "fixed_k": args.fixed_k, "rows": len(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
