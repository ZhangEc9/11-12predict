"""Leakage-safe rolling LightGBM LambdaRank backtest for customer-date SKU recommendations.

All labels come from Jan-Oct orders. The embedded Nov-Dec answer is intentionally never read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except ModuleNotFoundError as exc:  # pragma: no cover - environment prerequisite
    raise SystemExit(
        "Missing dependency: lightgbm. Install it with: "
        '"C:\\Users\\20667\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe" -m pip install lightgbm'
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "outputs" / "cleaned_orders_daily.csv"
COORD_PATH = ROOT / "TRAIN_01_10" / "opt.customers_coordinates.csv"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "outputs" / "models"

FEATURES = [
    "pair_age_days", "pair_log_qty", "pair_active_days", "pair_qty_28d", "pair_decay_30",
    "cycle_mismatch", "customer_active_days", "customer_distinct_skus", "customer_recency_days",
    "customer_median_basket", "sku_log_qty", "sku_qty_28d", "sku_active_days", "county_heat",
    "global_heat", "recent_global_heat", "is_personal_candidate", "is_county_candidate",
    "is_recent_global_candidate", "is_global_candidate", "day_of_week", "horizon_days",
]


def scale(values: pd.Series) -> pd.Series:
    if values.empty:
        return values.astype(float)
    return (values / max(float(values.quantile(0.99)), 1e-9)).clip(0, 1)


def metric(actual: set[str], predicted: set[str]) -> tuple[int, float, float, float]:
    hit = len(actual & predicted)
    precision = hit / len(predicted) if predicted else 0.0
    recall = hit / len(actual) if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return hit, precision, recall, f1


def macro_scores(frame: pd.DataFrame, score_col: str, top_k: int, alpha: float) -> tuple[dict[str, float], pd.DataFrame]:
    ranked = frame.sort_values(["group_id", score_col, "material_code"], ascending=[True, False, True])
    predicted = ranked.groupby("group_id", sort=False).head(top_k).groupby("group_id", sort=False)["material_code"].agg(set)
    groups = frame[["group_id", "customer_id", "actual_set", "is_cold_start"]].drop_duplicates("group_id")
    rows: list[dict[str, object]] = []
    for group in groups.itertuples(index=False):
        actual = group.actual_set
        pred = predicted.get(group.group_id, set())
        hit, precision, recall, f1 = metric(actual, pred)
        rows.append({
            "group_id": group.group_id, "customer_id": group.customer_id, "is_cold_start": group.is_cold_start,
            "hit": hit, "precision": precision, "recall": recall, "f1": f1,
        })
    sample = pd.DataFrame(rows)
    store = sample.groupby("customer_id", as_index=False).agg(
        store_precision=("precision", "mean"), store_recall=("recall", "mean"), store_f1=("f1", "mean"),
        zero_hit_rate=("hit", lambda x: float((x == 0).mean())),
    )
    overall = {
        "blend_alpha": alpha, "stores": int(len(store)), "samples": int(len(sample)),
        "macro_precision": float(store["store_precision"].mean()), "macro_recall": float(store["store_recall"].mean()),
        "macro_f1": float(store["store_f1"].mean()), "mean_store_zero_hit_rate": float(store["zero_hit_rate"].mean()),
    }
    return overall, sample


def add_source_candidates(candidates: list[tuple[str, str]], customer: str, skus: list[str], source: str) -> None:
    candidates.extend((sku, source) for sku in skus)


def snapshot(
    daily: pd.DataFrame,
    county_lookup: dict[str, str],
    cutoff: pd.Timestamp,
    history_top_n: int,
    county_top_n: int,
    global_top_n: int,
    include_positive_completion: bool,
) -> tuple[pd.DataFrame, float]:
    """Create customer-date ranking groups using only data available at cutoff."""
    target_end = cutoff + pd.offsets.MonthEnd(1)
    hist = daily.loc[daily["date"] <= cutoff].copy()
    future = daily.loc[(daily["date"] > cutoff) & (daily["date"] <= target_end)].copy()
    schedule = future[["customer_id", "date"]].drop_duplicates().copy()
    schedule["group_id"] = schedule["customer_id"].astype(str) + "|" + schedule["date"].dt.strftime("%Y-%m-%d")
    actual = future.groupby(["customer_id", "date"])["material_code"].agg(lambda values: set(map(str, values))).to_dict()
    schedule["actual_set"] = [actual[(customer, date)] for customer, date in zip(schedule["customer_id"], schedule["date"])]

    pair = hist.groupby(["customer_id", "material_code"], as_index=False).agg(
        last_date=("date", "max"), pair_total_qty=("amount", "sum"), pair_active_days=("date", "nunique")
    )
    pair["pair_age_days"] = (cutoff - pair["last_date"]).dt.days.astype(float)
    pair["pair_log_qty"] = np.log1p(pair["pair_total_qty"])
    pair["pair_active_days"] = pair["pair_active_days"].astype(float)
    pair["pair_decay_30"] = pair["pair_log_qty"] * np.exp(-pair["pair_age_days"] / 30.0)
    recent_pair = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=28)].groupby(["customer_id", "material_code"])["amount"].sum()
    pair["pair_qty_28d"] = pair.set_index(["customer_id", "material_code"]).index.map(recent_pair).fillna(0.0).astype(float)
    pair_dates = hist[["customer_id", "material_code", "date"]].drop_duplicates().sort_values(["customer_id", "material_code", "date"])
    pair_dates["gap"] = pair_dates.groupby(["customer_id", "material_code"])["date"].diff().dt.days
    interval = pair_dates.groupby(["customer_id", "material_code"])["gap"].mean()
    pair["pair_avg_interval"] = pair.set_index(["customer_id", "material_code"]).index.map(interval).fillna(0.0).astype(float)

    customer = hist.groupby("customer_id", as_index=False).agg(
        customer_active_days=("date", "nunique"), customer_distinct_skus=("material_code", "nunique"), customer_last_date=("date", "max")
    )
    baskets = hist.groupby(["customer_id", "date"])["material_code"].nunique().groupby("customer_id").median()
    customer["customer_median_basket"] = customer["customer_id"].map(baskets).fillna(0.0)
    customer["customer_recency_days"] = (cutoff - customer["customer_last_date"]).dt.days.astype(float)
    customer = customer.drop(columns="customer_last_date")

    sku = hist.groupby("material_code", as_index=False).agg(
        sku_total_qty=("amount", "sum"), sku_active_days=("date", "nunique")
    )
    recent_sku = hist.loc[hist["date"] > cutoff - pd.Timedelta(days=28)].groupby("material_code")["amount"].sum()
    sku["sku_qty_28d"] = sku["material_code"].map(recent_sku).fillna(0.0)
    sku["sku_log_qty"] = np.log1p(sku["sku_total_qty"])
    sku["global_heat"] = scale(sku.set_index("material_code")["sku_total_qty"]).reindex(sku["material_code"]).to_numpy()
    sku["recent_global_heat"] = scale(sku.set_index("material_code")["sku_qty_28d"]).reindex(sku["material_code"]).to_numpy()
    global_ranked = sku.sort_values(["global_heat", "material_code"], ascending=[False, True])["material_code"].astype(str).head(global_top_n).tolist()
    recent_ranked = sku.sort_values(["recent_global_heat", "material_code"], ascending=[False, True])["material_code"].astype(str).head(global_top_n).tolist()

    county_sku = hist.groupby(["county_level", "material_code"], as_index=False)["amount"].sum()
    county_sku["county_heat"] = county_sku.groupby("county_level")["amount"].transform(scale)
    county_ranked = {
        str(county): group.sort_values(["county_heat", "material_code"], ascending=[False, True])["material_code"].astype(str).head(county_top_n).tolist()
        for county, group in county_sku.groupby("county_level", sort=False)
    }

    customer_history = {str(customer_id): group for customer_id, group in pair.groupby("customer_id", sort=False)}
    candidate_rows: list[dict[str, object]] = []
    for customer_id in schedule["customer_id"].astype(str).unique():
        county = str(county_lookup.get(customer_id, "<unknown>"))
        history = customer_history.get(customer_id)
        source_map: dict[str, set[str]] = {}
        def put(skus: list[str], source: str) -> None:
            for material_code in skus:
                source_map.setdefault(str(material_code), set()).add(source)
        if history is not None and not history.empty:
            put(history.sort_values(["pair_decay_30", "material_code"], ascending=[False, True])["material_code"].astype(str).head(history_top_n).tolist(), "personal")
            put(history.sort_values(["pair_total_qty", "material_code"], ascending=[False, True])["material_code"].astype(str).head(history_top_n).tolist(), "personal")
        put(county_ranked.get(county, []), "county")
        put(recent_ranked, "recent_global")
        put(global_ranked, "global")
        for material_code, sources in source_map.items():
            candidate_rows.append({
                "customer_id": customer_id, "material_code": material_code,
                "is_personal_candidate": int("personal" in sources), "is_county_candidate": int("county" in sources),
                "is_recent_global_candidate": int("recent_global" in sources), "is_global_candidate": int("global" in sources),
            })
    candidates = pd.DataFrame(candidate_rows)
    groups = schedule.merge(candidates, on="customer_id", how="left", validate="many_to_many")
    positives = future[["customer_id", "date", "material_code"]].drop_duplicates().copy()
    positives["customer_id"] = positives["customer_id"].astype(str)
    positives["material_code"] = positives["material_code"].astype(str)
    if include_positive_completion:
        completed = schedule[["customer_id", "date", "group_id", "actual_set"]].merge(positives, on=["customer_id", "date"], how="inner")
        for col in ["is_personal_candidate", "is_county_candidate", "is_recent_global_candidate", "is_global_candidate"]:
            completed[col] = 0
        groups = pd.concat([groups, completed], ignore_index=True).drop_duplicates(["group_id", "material_code"], keep="first")
    groups["label"] = [int(material_code in actual_set) for material_code, actual_set in zip(groups["material_code"], groups["actual_set"])]
    covered = groups.groupby("group_id")["label"].sum() if not groups.empty else pd.Series(dtype=float)
    actual_sizes = schedule.set_index("group_id")["actual_set"].map(len)
    oracle_recall = float((covered.reindex(actual_sizes.index, fill_value=0.0) / actual_sizes).mean()) if len(schedule) else 0.0

    groups["county_level"] = groups["customer_id"].map(county_lookup).fillna("<unknown>")
    groups = groups.merge(pair, on=["customer_id", "material_code"], how="left")
    groups = groups.merge(customer, on="customer_id", how="left")
    groups = groups.merge(sku[["material_code", "sku_log_qty", "sku_qty_28d", "sku_active_days", "global_heat", "recent_global_heat"]], on="material_code", how="left")
    groups = groups.merge(county_sku[["county_level", "material_code", "county_heat"]], on=["county_level", "material_code"], how="left")
    groups["pair_age_days"] = groups["pair_age_days"].fillna(999.0)
    groups["pair_log_qty"] = groups["pair_log_qty"].fillna(0.0)
    groups["pair_active_days"] = groups["pair_active_days"].fillna(0.0)
    groups["pair_qty_28d"] = groups["pair_qty_28d"].fillna(0.0)
    groups["pair_decay_30"] = groups["pair_decay_30"].fillna(0.0)
    age_to_target = (groups["date"] - groups["last_date"]).dt.days
    groups["cycle_mismatch"] = np.where(
        groups["pair_avg_interval"].fillna(0).gt(0),
        np.abs(age_to_target - groups["pair_avg_interval"]) / np.maximum(groups["pair_avg_interval"], 7.0), 9.0,
    )
    groups["day_of_week"] = groups["date"].dt.dayofweek.astype(float)
    groups["horizon_days"] = (groups["date"] - cutoff).dt.days.astype(float)
    groups["is_cold_start"] = groups["customer_active_days"].isna().astype(int)
    groups["rule_score"] = groups["pair_decay_30"] + 0.08 * groups["county_heat"].fillna(0.0) + 0.10 * groups["global_heat"].fillna(0.0)
    for col in FEATURES:
        groups[col] = pd.to_numeric(groups[col], errors="coerce").fillna(0.0).astype("float32")
    groups = groups.sort_values(["group_id", "material_code"]).reset_index(drop=True)
    return groups, oracle_recall


def fit_and_score(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame, top_k: int, alphas: list[float], seed: int) -> tuple[list[dict[str, float]], pd.DataFrame, lgb.LGBMRanker]:
    train_group = train.groupby("group_id", sort=False).size().tolist()
    valid_group = valid.groupby("group_id", sort=False).size().tolist()
    model = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", ndcg_at=[top_k], n_estimators=600, learning_rate=0.04,
        num_leaves=31, min_child_samples=120, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.2, reg_lambda=1.0, random_state=seed, verbosity=-1,
    )
    model.fit(
        train[FEATURES], train["label"], group=train_group,
        eval_set=[(valid[FEATURES], valid["label"])], eval_group=[valid_group], eval_at=[top_k],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    test = test.copy()
    test["model_score"] = model.predict(test[FEATURES], num_iteration=model.best_iteration_)
    test["model_rank_score"] = 1.0 - test.groupby("group_id")["model_score"].rank(method="average", ascending=False, pct=True)
    test["rule_rank_score"] = 1.0 - test.groupby("group_id")["rule_score"].rank(method="average", ascending=False, pct=True)
    results: list[dict[str, float]] = []
    all_samples: list[pd.DataFrame] = []
    for alpha in alphas:
        column = f"blend_{alpha:g}"
        test[column] = (1.0 - alpha) * test["model_rank_score"] + alpha * test["rule_rank_score"]
        score, sample = macro_scores(test, column, top_k, alpha)
        results.append(score)
        sample["blend_alpha"] = alpha
        all_samples.append(sample)
    return results, pd.concat(all_samples, ignore_index=True), model


def main() -> int:
    parser = argparse.ArgumentParser(description="Rolling customer-date macro-F1 LightGBM LambdaRank backtest without holdout leakage.")
    parser.add_argument("--test-cutoffs", default="2025-06-30,2025-07-31,2025-08-31,2025-09-30")
    parser.add_argument("--train-start-cutoff", default="2025-03-31")
    parser.add_argument("--train-window-months", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--history-top-n", type=int, default=12)
    parser.add_argument("--county-top-n", type=int, default=8)
    parser.add_argument("--global-top-n", type=int, default=8)
    parser.add_argument("--blend-alphas", default="0,0.1,0.2,0.3")
    parser.add_argument("--prefix", default="lgbm_macro_f1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.train_window_months < 3:
        raise ValueError("--train-window-months must be at least 3: two train snapshots plus one early-stopping validation snapshot")

    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    test_cutoffs = pd.to_datetime([value.strip() for value in args.test_cutoffs.split(",") if value.strip()])
    train_start = pd.Timestamp(args.train_start_cutoff)
    alphas = [float(value.strip()) for value in args.blend_alphas.split(",") if value.strip()]
    if any(not 0.0 <= alpha <= 1.0 for alpha in alphas):
        raise ValueError("--blend-alphas must be between 0 and 1")

    daily = pd.read_csv(
        DAILY_PATH, usecols=["order_date", "customer_id", "material_code", "amount"],
        dtype={"order_date": "string", "customer_id": "string", "material_code": "string", "amount": "float32"}, encoding="utf-8-sig",
    )
    daily["date"] = pd.to_datetime(daily.pop("order_date"), format="%Y-%m-%d")
    coords = pd.read_csv(COORD_PATH, dtype={"customer_code": "string", "county_level": "string"})[["customer_code", "county_level"]].drop_duplicates("customer_code")
    county_lookup = coords.set_index("customer_code")["county_level"].fillna("<unknown>").astype(str).to_dict()
    daily["county_level"] = daily["customer_id"].map(county_lookup).fillna("<unknown>")

    summary_rows: list[dict[str, object]] = []
    sample_rows: list[pd.DataFrame] = []
    for test_cutoff in test_cutoffs:
        prior = pd.date_range(train_start, test_cutoff - pd.offsets.MonthEnd(1), freq="ME")
        prior = prior[-args.train_window_months:]
        if len(prior) < args.train_window_months:
            raise ValueError(f"Not enough training cutoffs before {test_cutoff.date()}; move --train-start-cutoff earlier")
        train_cutoffs, valid_cutoff = prior[:-1], prior[-1]
        print(f"[LGBM] test={test_cutoff.date()} train={[d.strftime('%Y-%m-%d') for d in train_cutoffs]} valid={valid_cutoff.date()}", flush=True)
        train_frames = []
        for cutoff in train_cutoffs:
            frame, _ = snapshot(daily, county_lookup, cutoff, args.history_top_n, args.county_top_n, args.global_top_n, True)
            train_frames.append(frame)
            print(f"  train snapshot {cutoff.date()}: {len(frame):,} candidate rows", flush=True)
        train = pd.concat(train_frames, ignore_index=True).sort_values(["group_id", "material_code"]).reset_index(drop=True)
        valid, valid_oracle = snapshot(daily, county_lookup, valid_cutoff, args.history_top_n, args.county_top_n, args.global_top_n, True)
        test, test_oracle = snapshot(daily, county_lookup, test_cutoff, args.history_top_n, args.county_top_n, args.global_top_n, False)
        results, samples, model = fit_and_score(train, valid, test, args.top_k, alphas, args.seed)
        model.booster_.save_model(str(MODEL_DIR / f"{args.prefix}_{test_cutoff.strftime('%Y%m%d')}.txt"))
        for result in results:
            result.update({
                "test_cutoff": test_cutoff.strftime("%Y-%m-%d"), "target_month": (test_cutoff + pd.offsets.MonthEnd(1)).strftime("%Y-%m"),
                "train_cutoffs": "|".join(date.strftime("%Y-%m-%d") for date in train_cutoffs), "valid_cutoff": valid_cutoff.strftime("%Y-%m-%d"),
                "train_rows": len(train), "valid_rows": len(valid), "test_rows": len(test), "candidate_oracle_recall": test_oracle,
                "best_iteration": int(model.best_iteration_ or model.n_estimators_),
            })
            summary_rows.append(result)
        samples["test_cutoff"] = test_cutoff.strftime("%Y-%m-%d")
        sample_rows.append(samples)
        print(pd.DataFrame(results).to_string(index=False), flush=True)

    summary = pd.DataFrame(summary_rows)
    samples = pd.concat(sample_rows, ignore_index=True)
    summary.to_csv(REPORT_DIR / f"{args.prefix}_summary.csv", index=False, encoding="utf-8-sig")
    samples.to_csv(REPORT_DIR / f"{args.prefix}_samples.csv", index=False, encoding="utf-8-sig")
    averaged = summary.groupby("blend_alpha", as_index=False).agg(
        macro_precision=("macro_precision", "mean"), macro_recall=("macro_recall", "mean"), macro_f1=("macro_f1", "mean"),
        mean_store_zero_hit_rate=("mean_store_zero_hit_rate", "mean"), candidate_oracle_recall=("candidate_oracle_recall", "mean"),
    ).sort_values("macro_f1", ascending=False)
    averaged.to_csv(REPORT_DIR / f"{args.prefix}_average.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "data_boundary": "only Jan-Oct cleaned orders; never reads the embedded Nov-Dec answer",
        "objective": "LightGBM LambdaRank grouped by customer_id + actual historical order date",
        "top_k": args.top_k, "candidate_pool": {"history_top_n": args.history_top_n, "county_top_n": args.county_top_n, "global_and_recent_top_n": args.global_top_n},
        "train_window_months": args.train_window_months, "blend_alphas": alphas, "features": FEATURES,
        "outputs": {"summary": f"reports/{args.prefix}_summary.csv", "average": f"reports/{args.prefix}_average.csv", "samples": f"reports/{args.prefix}_samples.csv"},
    }
    (REPORT_DIR / f"{args.prefix}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nAverage macro F1 by blend:")
    print(averaged.to_string(index=False))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
