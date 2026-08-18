"""Tune decay horizon and history-strength-based recommendation counts on rolling data."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
CUTOFFS = pd.to_datetime(["2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"])
DECAYS = (21.0, 30.0, 45.0, 60.0)
THRESHOLDS = ((1, 4, 10), (1, 5, 12), (2, 5, 10), (2, 8, 15), (3, 8, 15))
K_VALUES = ((1, 3, 5, 7), (2, 3, 5, 7), (2, 4, 6, 8), (3, 5, 7, 10))


def choose_k(repeat_skus: int, thresholds: tuple[int, int, int], values: tuple[int, int, int, int]) -> int:
    if repeat_skus <= thresholds[0]:
        return values[0]
    if repeat_skus <= thresholds[1]:
        return values[1]
    if repeat_skus <= thresholds[2]:
        return values[2]
    return values[3]


def main() -> int:
    daily = pd.read_csv(DAILY_PATH, usecols=["order_date", "customer_id", "material_code", "amount"], dtype={"order_date": "string", "customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig")
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    configs = list(itertools.product(DECAYS, THRESHOLDS, K_VALUES))
    score_rows = []
    for cutoff in CUTOFFS:
        target_end = cutoff + pd.offsets.MonthEnd(1)
        hist = daily.loc[daily["date"] <= cutoff]
        future = daily.loc[(daily["date"] > cutoff) & (daily["date"] <= target_end)]
        actual = future.groupby("customer_id")["material_code"].agg(lambda x: set(x)).to_dict()
        pair = hist.groupby(["customer_id", "material_code"], as_index=False).agg(last_date=("date", "max"), total_qty=("amount", "sum"), active_days=("date", "nunique"))
        pair["age_days"] = (cutoff - pair["last_date"]).dt.days
        customer_stats = pair.groupby("customer_id").agg(history_skus=("material_code", "size"), repeat_skus=("active_days", lambda x: int((x >= 2).sum()))).to_dict("index")
        top_by_decay = {}
        for decay in DECAYS:
            frame = pair.copy()
            frame["score"] = frame["total_qty"] * np.exp(-frame["age_days"] / decay)
            frame = frame.sort_values(["customer_id", "score", "material_code"], ascending=[True, False, True])
            top_by_decay[decay] = frame.groupby("customer_id").head(10).groupby("customer_id")["material_code"].agg(list).to_dict()
        for decay, thresholds, values in configs:
            p_sum = r_sum = f_sum = 0.0
            n = 0
            for customer, truth in actual.items():
                if not truth:
                    continue
                repeat = int(customer_stats.get(customer, {}).get("repeat_skus", 0))
                k = min(10, choose_k(repeat, thresholds, values))
                pred = set(top_by_decay[decay].get(customer, [])[:k])
                hit = len(pred & truth)
                precision = hit / len(pred) if pred else 0.0
                recall = hit / len(truth)
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                p_sum += precision; r_sum += recall; f_sum += f1; n += 1
            score_rows.append({"cutoff": cutoff.strftime("%Y-%m-%d"), "decay_days": decay, "thresholds": "|".join(map(str, thresholds)), "k_values": "|".join(map(str, values)), "macro_precision": p_sum / n, "macro_recall": r_sum / n, "macro_f1": f_sum / n, "customers": n})
    scores = pd.DataFrame(score_rows)
    summary = scores.groupby(["decay_days", "thresholds", "k_values"], as_index=False)[["macro_precision", "macro_recall", "macro_f1"]].mean().sort_values("macro_f1", ascending=False)
    best = summary.iloc[0].to_dict()
    REPORT_DIR = ROOT / "reports"
    REPORT_DIR.mkdir(exist_ok=True)
    scores.to_csv(REPORT_DIR / "dynamic_k_tuning_scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(REPORT_DIR / "dynamic_k_tuning_summary.csv", index=False, encoding="utf-8-sig")
    with (REPORT_DIR / "dynamic_k_tuning_best.json").open("w", encoding="utf-8") as f:
        json.dump(best, f, ensure_ascii=False, indent=2)
    print(summary.head(10).to_string(index=False))
    print("\nBEST")
    print(json.dumps(best, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
