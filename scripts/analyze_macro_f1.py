"""Reproduce the fixed-answer scorer and break results down by store/month/frequency."""

from __future__ import annotations

import csv
import io
import json
import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANSWER_HTML = ROOT / "submission_F1_scoring_system_fixed_answer.html"
SUBMISSION = ROOT / "outputs" / "submission.csv"
CUSTOMER_FEATURES = ROOT / "outputs" / "features" / "customer_features.csv"
REPORT_DIR = ROOT / "reports"
DEFAULT_AS_OF = "2025-10-31"


def sku_set(value: object) -> set[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {part.strip() for part in str(value).split("|") if part.strip()}


def load_answer(path: Path) -> pd.DataFrame:
    html = path.read_text(encoding="utf-8")
    match = re.search(r'<script type="text/plain" id="embeddedAnswer">(.*?)</script>', html, flags=re.S)
    if not match:
        raise RuntimeError("embedded answer not found")
    rows = list(csv.DictReader(io.StringIO(match.group(1).strip())))
    frame = pd.DataFrame(rows, dtype="string")
    return frame[["customer_id", "recommend_date", "recommendations"]]


def metric(actual: set[str], predicted: set[str]) -> tuple[int, float, float, float]:
    hit = len(actual & predicted)
    precision = hit / len(predicted) if predicted else 0.0
    recall = hit / len(actual) if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return hit, precision, recall, f1


def macro(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Average sample metrics within stores, then stores within each group."""
    store_cols = [*group_cols, "customer_id"]
    store = frame.groupby(store_cols, dropna=False).agg(
        sample_count=("f1", "size"),
        store_precision=("precision", "mean"),
        store_recall=("recall", "mean"),
        store_f1=("f1", "mean"),
        mean_pred_k=("predicted_k", "mean"),
        mean_actual_k=("actual_k", "mean"),
        zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    ).reset_index()
    if group_cols:
        result = store.groupby(group_cols, dropna=False).agg(
            stores=("customer_id", "nunique"),
            samples=("sample_count", "sum"),
            macro_precision=("store_precision", "mean"),
            macro_recall=("store_recall", "mean"),
            macro_f1=("store_f1", "mean"),
            mean_store_pred_k=("mean_pred_k", "mean"),
            mean_store_actual_k=("mean_actual_k", "mean"),
            mean_store_zero_hit_rate=("zero_hit_rate", "mean"),
        ).reset_index()
    else:
        result = pd.DataFrame([{
            "stores": int(store["customer_id"].nunique()),
            "samples": int(store["sample_count"].sum()),
            "macro_precision": float(store["store_precision"].mean()),
            "macro_recall": float(store["store_recall"].mean()),
            "macro_f1": float(store["store_f1"].mean()),
            "mean_store_pred_k": float(store["mean_pred_k"].mean()),
            "mean_store_actual_k": float(store["mean_actual_k"].mean()),
            "mean_store_zero_hit_rate": float(store["zero_hit_rate"].mean()),
        }])
    return result, store


def horizon_bucket(days: pd.Series) -> pd.Series:
    """Business-readable forecast-horizon buckets relative to the last history date."""
    return pd.Series(
        np.select(
            [days <= 10, days <= 20, days <= 30, days <= 45, days <= 62],
            ["01-10d", "11-20d", "21-30d", "31-45d", "46-62d"],
            default="63d+",
        ),
        index=days.index,
        dtype="string",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate an existing submission with store-level macro F1.")
    parser.add_argument("--submission", type=Path, default=SUBMISSION)
    parser.add_argument("--answer-html", type=Path, default=ANSWER_HTML)
    parser.add_argument("--report-prefix", default="macro_f1")
    parser.add_argument("--as-of-date", default=DEFAULT_AS_OF, help="Last date available to the forecast, YYYY-MM-DD.")
    args = parser.parse_args()
    submission_path = args.submission if args.submission.is_absolute() else ROOT / args.submission
    answer_path = args.answer_html if args.answer_html.is_absolute() else ROOT / args.answer_html
    prefix = args.report_prefix
    as_of = pd.Timestamp(args.as_of_date)
    REPORT_DIR.mkdir(exist_ok=True)
    answer = load_answer(answer_path).rename(columns={"recommendations": "actual_text"})
    submission = pd.read_csv(submission_path, dtype="string", encoding="utf-8-sig").rename(columns={"recommendations": "predicted_text"})
    key_cols = ["customer_id", "recommend_date"]
    if submission.duplicated(key_cols).any():
        raise ValueError("submission has duplicate customer_id + recommend_date")
    frame = answer.merge(submission[key_cols + ["predicted_text"]], on=key_cols, how="left", validate="one_to_one")
    frame["predicted_text"] = frame["predicted_text"].fillna("")
    frame["month"] = frame["recommend_date"].str[:6]
    frame["recommend_datetime"] = pd.to_datetime(frame["recommend_date"], format="%Y%m%d", errors="raise")
    frame["days_from_as_of"] = (frame["recommend_datetime"] - as_of).dt.days
    frame["horizon_bucket"] = horizon_bucket(frame["days_from_as_of"])
    frame["actual_set"] = frame["actual_text"].map(sku_set)
    frame["predicted_set"] = frame["predicted_text"].map(sku_set)
    metrics = [metric(actual, predicted) for actual, predicted in zip(frame["actual_set"], frame["predicted_set"])]
    frame[["hit", "precision", "recall", "f1"]] = pd.DataFrame(metrics, index=frame.index)
    frame["actual_k"] = frame["actual_set"].map(len)
    frame["predicted_k"] = frame["predicted_set"].map(len)

    if CUSTOMER_FEATURES.exists():
        features = pd.read_csv(CUSTOMER_FEATURES, usecols=["customer_id", "customer_active_days", "customer_order_rows", "customer_distinct_skus"], dtype={"customer_id": "string"}, encoding="utf-8-sig")
        features = features.drop_duplicates("customer_id")
        seen = features["customer_active_days"].notna()
        seen_values = features.loc[seen, "customer_active_days"].astype(float)
        p25, p75 = seen_values.quantile([0.25, 0.75]).tolist()
        frame = frame.merge(features, on="customer_id", how="left", validate="many_to_one")
        frame["store_segment"] = np.select(
            [frame["customer_active_days"].isna(), frame["customer_active_days"] <= p25, frame["customer_active_days"] >= p75],
            ["cold_start", "low_frequency", "high_frequency"],
            default="mid_frequency",
        )
    else:
        p25 = p75 = None
        frame["store_segment"] = "unknown"

    overall_summary, store_all = macro(frame, [])
    month_summary, store_month = macro(frame, ["month"])
    date_summary, store_date = macro(frame, ["recommend_date"])
    horizon_summary, store_horizon = macro(frame, ["horizon_bucket"])
    segment_summary, store_segment = macro(frame, ["store_segment"])
    month_segment_summary, store_month_segment = macro(frame, ["month", "store_segment"])
    k_summary, store_k = macro(frame, ["predicted_k"])
    basket_summary, store_basket = macro(frame, ["actual_k", "predicted_k"])

    zero_hit_stores = store_all.assign(all_samples_zero_hit=store_all["zero_hit_rate"].eq(1.0))
    zero_hit_summary = pd.DataFrame([{
        "stores": int(len(zero_hit_stores)),
        "stores_all_samples_zero_hit": int(zero_hit_stores["all_samples_zero_hit"].sum()),
        "share_stores_all_samples_zero_hit": float(zero_hit_stores["all_samples_zero_hit"].mean()),
        "mean_store_sample_zero_hit_rate": float(zero_hit_stores["zero_hit_rate"].mean()),
    }])

    # Store-level report includes sample and macro metrics, with the exact scorer aggregation.
    store_all.to_csv(REPORT_DIR / f"{prefix}_store.csv", index=False, encoding="utf-8-sig")
    store_month.to_csv(REPORT_DIR / f"{prefix}_store_month.csv", index=False, encoding="utf-8-sig")
    store_date.to_csv(REPORT_DIR / f"{prefix}_store_date.csv", index=False, encoding="utf-8-sig")
    store_horizon.to_csv(REPORT_DIR / f"{prefix}_store_horizon.csv", index=False, encoding="utf-8-sig")
    store_segment.to_csv(REPORT_DIR / f"{prefix}_segment.csv", index=False, encoding="utf-8-sig")
    store_month_segment.to_csv(REPORT_DIR / f"{prefix}_month_segment.csv", index=False, encoding="utf-8-sig")
    store_k.to_csv(REPORT_DIR / f"{prefix}_k.csv", index=False, encoding="utf-8-sig")
    store_basket.to_csv(REPORT_DIR / f"{prefix}_basket.csv", index=False, encoding="utf-8-sig")
    overall_summary.to_csv(REPORT_DIR / f"{prefix}_overall_summary.csv", index=False, encoding="utf-8-sig")
    month_summary.to_csv(REPORT_DIR / f"{prefix}_month_summary.csv", index=False, encoding="utf-8-sig")
    date_summary.to_csv(REPORT_DIR / f"{prefix}_date_summary.csv", index=False, encoding="utf-8-sig")
    horizon_summary.to_csv(REPORT_DIR / f"{prefix}_horizon_summary.csv", index=False, encoding="utf-8-sig")
    segment_summary.to_csv(REPORT_DIR / f"{prefix}_segment_summary.csv", index=False, encoding="utf-8-sig")
    month_segment_summary.to_csv(REPORT_DIR / f"{prefix}_month_segment_summary.csv", index=False, encoding="utf-8-sig")
    k_summary.to_csv(REPORT_DIR / f"{prefix}_k_summary.csv", index=False, encoding="utf-8-sig")
    basket_summary.to_csv(REPORT_DIR / f"{prefix}_basket_summary.csv", index=False, encoding="utf-8-sig")
    zero_hit_summary.to_csv(REPORT_DIR / f"{prefix}_zero_hit_summary.csv", index=False, encoding="utf-8-sig")
    frame.drop(columns=["actual_set", "predicted_set"]).to_csv(REPORT_DIR / f"{prefix}_sample.csv", index=False, encoding="utf-8-sig")

    quantiles = store_all["store_f1"].quantile([0, .1, .25, .5, .75, .9, 1]).to_dict()
    quantile_table = pd.DataFrame({"quantile": list(quantiles), "store_f1": list(quantiles.values())})
    quantile_table.to_csv(REPORT_DIR / f"{prefix}_store_f1_quantiles.csv", index=False, encoding="utf-8-sig")
    bottom = store_all.sort_values(["store_f1", "sample_count"]).head(20)
    summary = {
        "answer_samples": int(len(answer)),
        "submission_samples": int(len(submission)),
        "stores": int(frame["customer_id"].nunique()),
        "missing_submission_samples": int(frame["predicted_text"].eq("").sum()),
        "macro_precision": float(store_all["store_precision"].mean()),
        "macro_recall": float(store_all["store_recall"].mean()),
        "macro_f1": float(store_all["store_f1"].mean()),
        "sample_precision": float(frame["precision"].mean()),
        "sample_recall": float(frame["recall"].mean()),
        "sample_f1": float(frame["f1"].mean()),
        "as_of_date": as_of.strftime("%Y-%m-%d"),
        "monthly_macro": month_summary.to_dict("records"),
        "horizon_macro": horizon_summary.to_dict("records"),
        "segment_macro": segment_summary.to_dict("records"),
        "month_segment_macro": month_segment_summary.to_dict("records"),
        "k_macro": k_summary.to_dict("records"),
        "basket_macro": basket_summary.to_dict("records"),
        "zero_hit_store_summary": zero_hit_summary.to_dict("records"),
        "store_f1_quantiles": {str(k): float(v) for k, v in quantiles.items()},
        "stores_f1_zero": int((store_all["store_f1"] == 0).sum()),
        "stores_f1_below_0_1": int((store_all["store_f1"] < 0.1).sum()),
        "frequency_thresholds_active_days": {"p25": p25, "p75": p75},
        "outputs": {
            "sample": f"reports/{prefix}_sample.csv",
            "store": f"reports/{prefix}_store.csv",
            "store_month": f"reports/{prefix}_store_month.csv",
            "store_date": f"reports/{prefix}_store_date.csv",
            "store_horizon": f"reports/{prefix}_store_horizon.csv",
            "segment": f"reports/{prefix}_segment.csv",
            "month_segment": f"reports/{prefix}_month_segment.csv",
            "month_summary": f"reports/{prefix}_month_summary.csv",
            "date_summary": f"reports/{prefix}_date_summary.csv",
            "horizon_summary": f"reports/{prefix}_horizon_summary.csv",
            "segment_summary": f"reports/{prefix}_segment_summary.csv",
            "month_segment_summary": f"reports/{prefix}_month_segment_summary.csv",
            "k_summary": f"reports/{prefix}_k_summary.csv",
            "basket_summary": f"reports/{prefix}_basket_summary.csv",
            "zero_hit_summary": f"reports/{prefix}_zero_hit_summary.csv",
            "store_f1_quantiles": f"reports/{prefix}_store_f1_quantiles.csv",
        },
        "bottom_stores": bottom[["customer_id", "sample_count", "store_precision", "store_recall", "store_f1"]].to_dict("records"),
    }
    with (REPORT_DIR / f"{prefix}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
