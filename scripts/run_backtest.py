"""Rolling-origin evaluation of three recommendation baselines and wide candidates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
COORD_PATH = ROOT / "TRAIN_01_10" / "opt.customers_coordinates.csv"
REPORT_DIR = ROOT / "reports"
CUTOFFS = pd.to_datetime(["2025-06-30", "2025-07-31", "2025-08-31", "2025-09-30"])
TOP_KS = (3, 5, 10)


def _ranked_lists(frame: pd.DataFrame, score: str, ks: tuple[int, ...], ascending: bool = False) -> dict[int, dict[str, list[str]]]:
    ordered = frame.sort_values(["customer_id", score, "last_date", "material_code"], ascending=[True, ascending, False, True])
    result = {}
    for k in ks:
        result[k] = ordered.groupby("customer_id", sort=False).head(k).groupby("customer_id")["material_code"].agg(list).to_dict()
    return result


def _metrics(pred: dict[str, list[str]], actual: dict[str, set[str]], k: int) -> tuple[float, float, float, int]:
    rows = []
    for customer, truth in actual.items():
        if not truth:
            continue
        got = set(pred.get(customer, [])[:k])
        hits = len(got & truth)
        recall = hits / len(truth)
        precision = hits / k
        dcg = sum(1.0 / np.log2(i + 2) for i, sku in enumerate(pred.get(customer, [])[:k]) if sku in truth)
        ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(truth))))
        rows.append((recall, precision, dcg / ideal if ideal else 0.0))
    if not rows:
        return 0.0, 0.0, 0.0, 0
    values = np.asarray(rows)
    return float(values[:, 0].mean()), float(values[:, 1].mean()), float(values[:, 2].mean()), len(rows)


def main() -> int:
    REPORT_DIR.mkdir(exist_ok=True)
    daily = pd.read_csv(
        DAILY_PATH,
        usecols=["order_date", "customer_id", "material_code", "amount", "order_rows"],
        dtype={"order_date": "string", "customer_id": "string", "material_code": "string", "amount": "float32", "order_rows": "int32"},
        encoding="utf-8-sig",
    )
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    coords = pd.read_csv(COORD_PATH, dtype={"customer_code": "string", "county_level": "string"})[["customer_code", "county_level"]].drop_duplicates("customer_code")
    coords = coords.rename(columns={"customer_code": "customer_id"})
    daily = daily.merge(coords, on="customer_id", how="left")
    daily["county_level"] = daily["county_level"].fillna("<unknown>")

    metric_rows = []
    recall_rows = []
    for cutoff in CUTOFFS:
        target_end = cutoff + pd.offsets.MonthEnd(1)
        hist = daily.loc[daily["date"] <= cutoff].copy()
        future = daily.loc[(daily["date"] > cutoff) & (daily["date"] <= target_end)]
        actual = future.groupby("customer_id")["material_code"].agg(lambda x: set(x)).to_dict()
        actual_customers = set(actual)
        if not actual_customers:
            continue

        pair = hist.groupby(["customer_id", "material_code"], as_index=False).agg(
            last_date=("date", "max"), total_qty=("amount", "sum"), order_rows=("order_rows", "sum"), active_days=("date", "nunique")
        )
        pair["age_days"] = (cutoff - pair["last_date"]).dt.days
        pair["decay_score"] = pair["total_qty"] * np.exp(-pair["age_days"] / 30.0)
        pair["recent_score"] = -pair["age_days"]
        global_top = hist.groupby("material_code")["amount"].sum().nlargest(30).index.tolist()
        group_top = hist.groupby(["county_level", "material_code"])["amount"].sum().reset_index()
        group_top = group_top.sort_values(["county_level", "amount", "material_code"], ascending=[True, False, True])
        group_top = group_top.groupby("county_level").head(30).groupby("county_level")["material_code"].agg(set).to_dict()
        customer_county = hist.groupby("customer_id")["county_level"].agg(lambda x: x.mode().iat[0] if not x.mode().empty else "<unknown>").to_dict()

        # Candidate recall: all historical pairs plus a wide group/global pool.
        history_pairs = pair.groupby("customer_id")["material_code"].agg(set).to_dict()
        candidate_hit = 0
        candidate_total = 0
        candidate_sizes = []
        for customer, truth in actual.items():
            county = customer_county.get(customer, "<unknown>")
            candidates = history_pairs.get(customer, set()) | group_top.get(county, set()) | set(global_top)
            candidate_sizes.append(len(candidates))
            candidate_hit += len(set(truth) & candidates)
            candidate_total += len(truth)
        recall_rows.append({
            "cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": target_end.strftime("%Y-%m"),
            "customers_with_future_orders": len(actual), "candidate_recall": candidate_hit / candidate_total if candidate_total else 0.0,
            "candidate_size_mean": float(np.mean(candidate_sizes)), "candidate_size_p50": float(np.median(candidate_sizes)),
            "candidate_size_p95": float(np.quantile(candidate_sizes, 0.95)), "global_pool_size": len(global_top),
        })

        for method, score, ascending in [("last_order", "recent_score", False), ("customer_history_top", "total_qty", False), ("time_decay_top", "decay_score", False)]:
            predictions = _ranked_lists(pair, score, TOP_KS, ascending=ascending)
            for k in TOP_KS:
                recall, precision, ndcg, n = _metrics(predictions[k], actual, k)
                metric_rows.append({"cutoff": cutoff.strftime("%Y-%m-%d"), "target_month": target_end.strftime("%Y-%m"), "method": method, "k": k, "customers": n, "macro_recall": recall, "macro_precision": precision, "macro_ndcg": ndcg})

    metrics = pd.DataFrame(metric_rows)
    recalls = pd.DataFrame(recall_rows)
    metrics.to_csv(REPORT_DIR / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
    recalls.to_csv(REPORT_DIR / "candidate_recall.csv", index=False, encoding="utf-8-sig")
    summary = {
        "cutoffs": [x.strftime("%Y-%m-%d") for x in CUTOFFS], "methods": ["last_order", "customer_history_top", "time_decay_top"],
        "top_ks": list(TOP_KS), "candidate_definition": "all historical customer-SKU pairs union county-level top-30 union global top-30",
        "reports": {"metrics": "reports/backtest_metrics.csv", "candidate_recall": "reports/candidate_recall.csv"},
    }
    with (REPORT_DIR / "backtest_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(metrics.to_string(index=False))
    print("\nCandidate recall:")
    print(recalls.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
