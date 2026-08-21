"""Chunked cleaning and audit for the Jan-Oct 2025 order facts."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPRO_ORDERS = ROOT / "reproducibility_data" / "orders_minimal.csv.gz"
INPUT = REPRO_ORDERS if REPRO_ORDERS.is_file() else ROOT / "TRAIN_01_10" / "orders.csv"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
CHUNK_SIZE = 200_000

ORDER_COLUMNS = [
    "bottler_code", "sales_vch", "order_date", "customer_id",
    "material_code", "amount", "gross_income", "order_stat",
]
COMPLETED = {"已完成", "报账完毕"}
CANCELLED = "订单已取消"
FROZEN = "订单交货冻结"
UNSETTLED = "Billing未结算"


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def main() -> int:
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    cleaned_path = OUTPUT_DIR / "cleaned_orders.csv"
    daily_path = OUTPUT_DIR / "cleaned_orders_daily.csv"
    returns_path = OUTPUT_DIR / "returns_orders.csv"
    for path in (cleaned_path, daily_path, returns_path):
        if path.exists():
            path.unlink()

    status_counts: Counter[str] = Counter()
    monthly = defaultdict(lambda: {"rows": 0, "amount": 0.0, "customers": set(), "skus": set()})
    daily = defaultdict(lambda: {"rows": 0, "amount": 0.0, "customers": set(), "skus": set()})
    invalid_dates = 0
    invalid_amount = 0
    invalid_gross_income = 0
    negative_rows = 0
    negative_amount_total = 0.0
    positive_amounts: list[np.ndarray] = []
    total_rows = 0

    # First pass collects quality counters and the distribution used for an audit threshold.
    for chunk in pd.read_csv(INPUT, dtype="string", chunksize=CHUNK_SIZE):
        total_rows += len(chunk)
        status_counts.update(chunk["order_stat"].fillna("<NA>").tolist())
        dates = pd.to_datetime(chunk["order_date"], format="%Y%m%d", errors="coerce")
        invalid_dates += int(dates.isna().sum())
        amount = pd.to_numeric(chunk["amount"], errors="coerce")
        gross = pd.to_numeric(chunk["gross_income"], errors="coerce")
        invalid_amount += int(amount.isna().sum())
        invalid_gross_income += int(gross.isna().sum())
        negative_rows += int((amount < 0).sum())
        negative_amount_total += float(amount[amount < 0].sum())
        positive_amounts.append(amount[amount > 0].to_numpy(dtype="float64"))
        valid_date = dates.notna()
        for month, frame in chunk.loc[valid_date].assign(_date=dates[valid_date]).groupby(
            chunk.loc[valid_date, "order_date"].str[:6]
        ):
            m = monthly[str(month)]
            m["rows"] += len(frame)
            m["amount"] += float(pd.to_numeric(frame["amount"], errors="coerce").fillna(0).sum())
            m["customers"].update(frame["customer_id"].dropna().tolist())
            m["skus"].update(frame["material_code"].dropna().tolist())
        for day, frame in chunk.loc[valid_date].assign(_date=dates[valid_date]).groupby("_date"):
            d = daily[day.strftime("%Y-%m-%d")]
            d["rows"] += len(frame)
            d["amount"] += float(pd.to_numeric(frame["amount"], errors="coerce").fillna(0).sum())
            d["customers"].update(frame["customer_id"].dropna().tolist())
            d["skus"].update(frame["material_code"].dropna().tolist())

    amount_values = np.concatenate(positive_amounts) if positive_amounts else np.array([], dtype=float)
    p999 = float(np.quantile(amount_values, 0.999)) if len(amount_values) else None
    p9999 = float(np.quantile(amount_values, 0.9999)) if len(amount_values) else None

    row_count = 0
    main_extreme_p999 = 0
    main_extreme_p9999 = 0
    daily_parts: list[pd.DataFrame] = []
    # Second pass writes the main training set and a separate return/credit file.
    for chunk in pd.read_csv(INPUT, dtype="string", chunksize=CHUNK_SIZE):
        dates = pd.to_datetime(chunk["order_date"], format="%Y%m%d", errors="coerce")
        amount = pd.to_numeric(chunk["amount"], errors="coerce")
        gross = pd.to_numeric(chunk["gross_income"], errors="coerce")
        chunk["order_date"] = dates.dt.strftime("%Y-%m-%d")
        chunk["amount"] = amount
        chunk["gross_income"] = gross
        chunk["is_extreme_amount_p999"] = (amount > p999) if p999 is not None else False
        chunk["is_extreme_amount_p9999"] = (amount > p9999) if p9999 is not None else False
        valid = dates.notna() & amount.notna() & gross.notna()
        main = valid & chunk["order_stat"].isin(COMPLETED) & (amount > 0)
        returns = valid & (amount < 0)
        if returns.any():
            chunk.loc[returns].to_csv(returns_path, mode="a", header=not returns_path.exists(), index=False, encoding="utf-8-sig")
        if not main.any():
            continue
        selected = chunk.loc[main, ORDER_COLUMNS + ["is_extreme_amount_p999", "is_extreme_amount_p9999"]].copy()
        main_extreme_p999 += int(selected["is_extreme_amount_p999"].sum())
        main_extreme_p9999 += int(selected["is_extreme_amount_p9999"].sum())
        selected.to_csv(cleaned_path, mode="a", header=not cleaned_path.exists(), index=False, encoding="utf-8-sig")
        row_count += len(selected)
        grouped = selected.groupby(["order_date", "customer_id", "material_code"], as_index=False).agg(
            amount=("amount", "sum"), gross_income=("gross_income", "sum"), order_rows=("amount", "size")
        )
        daily_parts.append(grouped)

    if daily_parts:
        daily_frame = pd.concat(daily_parts, ignore_index=True)
        daily_frame = daily_frame.groupby(["order_date", "customer_id", "material_code"], as_index=False).agg(
            amount=("amount", "sum"), gross_income=("gross_income", "sum"), order_rows=("order_rows", "sum")
        )
        daily_frame.to_csv(daily_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["order_date", "customer_id", "material_code", "amount", "gross_income", "order_rows"]).to_csv(
            daily_path, index=False, encoding="utf-8-sig"
        )

    cleaned_monthly_report = []
    if daily_parts:
        daily_frame["month"] = daily_frame["order_date"].str[:7]
        for month, frame in daily_frame.groupby("month", sort=True):
            cleaned_monthly_report.append({
                "month": month.replace("-", ""),
                "rows": int(frame["order_rows"].sum()),
                "amount": round(float(frame["amount"].sum()), 3),
                "customers": int(frame["customer_id"].nunique()),
                "skus": int(frame["material_code"].nunique()),
            })

    monthly_report = []
    for month in sorted(monthly):
        m = monthly[month]
        monthly_report.append({"month": month, "rows": m["rows"], "amount": round(m["amount"], 3),
                               "customers": len(m["customers"]), "skus": len(m["skus"])})
    daily_report = []
    for date in sorted(daily):
        d = daily[date]
        daily_report.append({"date": date, "rows": d["rows"], "amount": round(d["amount"], 3),
                             "customers": len(d["customers"]), "skus": len(d["skus"])})
    report = {
        "input": str(INPUT.relative_to(ROOT)),
        "total_rows": total_rows,
        "main_clean_rows": row_count,
        "cleaning_rule": "order_stat in {已完成, 报账完毕} and amount > 0 and valid dates/numerics",
        "excluded_status_rows": {k: int(status_counts[k]) for k in (CANCELLED, FROZEN, UNSETTLED)},
        "status_counts": dict(status_counts),
        "negative_amount_rows": negative_rows,
        "negative_amount_total": round(negative_amount_total, 3),
        "invalid_dates": invalid_dates,
        "invalid_amount": invalid_amount,
        "invalid_gross_income": invalid_gross_income,
        "positive_amount_p999": p999,
        "positive_amount_p9999": p9999,
        "main_extreme_rows_p999": main_extreme_p999,
        "main_extreme_rows_p9999": main_extreme_p9999,
        "extreme_flag_policy": "flag only; no winsorization or deletion",
        "monthly": monthly_report,
        "cleaned_monthly": cleaned_monthly_report,
        "daily": daily_report,
        "outputs": {
            "cleaned_orders": str(cleaned_path.relative_to(ROOT)),
            "cleaned_orders_daily": str(daily_path.relative_to(ROOT)),
            "returns_orders": str(returns_path.relative_to(ROOT)),
        },
    }
    with (REPORT_DIR / "cleaning_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, default=_json_default)
    pd.DataFrame(monthly_report).to_csv(REPORT_DIR / "monthly_cleaning_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cleaned_monthly_report).to_csv(REPORT_DIR / "monthly_cleaned_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily_report).to_csv(REPORT_DIR / "daily_cleaning_summary.csv", index=False, encoding="utf-8-sig")
    print(json.dumps({k: report[k] for k in ["total_rows", "main_clean_rows", "status_counts", "negative_amount_rows", "invalid_dates", "invalid_amount", "invalid_gross_income", "positive_amount_p999", "positive_amount_p9999"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
