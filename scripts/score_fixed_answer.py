"""Reproduce the embedded HTML F1 scorer without using its answer for training."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sku_set(value: str) -> set[str]:
    return {x.strip() for x in value.split("|") if x.strip()}


def main() -> None:
    html = (ROOT / "submission_F1_scoring_system_fixed_answer.html").read_text(encoding="utf-8")
    match = re.search(r'<script type="text/plain" id="embeddedAnswer">(.*?)</script>', html, flags=re.S)
    if not match:
        raise RuntimeError("embedded answer not found")
    answers = list(csv.DictReader(io.StringIO(match.group(1).strip())))
    with (ROOT / "outputs" / "submission.csv").open(encoding="utf-8-sig", newline="") as handle:
        submissions = list(csv.DictReader(handle))
    submission_map = {(r["customer_id"].strip(), r["recommend_date"].strip()): sku_set(r.get("recommendations", "")) for r in submissions}
    answer_keys = set()
    stores: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    missing = 0
    for row in answers:
        key = (row["customer_id"].strip(), row["recommend_date"].strip())
        answer_keys.add(key)
        actual = sku_set(row.get("recommendations", ""))
        predicted = submission_map.get(key, set())
        hit = len(actual & predicted)
        acceptance = hit / len(predicted) if predicted else 0.0
        hit_rate = hit / len(actual) if actual else 0.0
        f1 = 2 * acceptance * hit_rate / (acceptance + hit_rate) if acceptance + hit_rate else 0.0
        if key not in submission_map:
            missing += 1
        agg = stores[key[0]]
        agg[0] += acceptance
        agg[1] += hit_rate
        agg[2] += f1
        agg[3] += 1
    store_scores = [(v[0] / v[3], v[1] / v[3], v[2] / v[3]) for v in stores.values()]
    extra = sum(key not in answer_keys for key in submission_map)
    n_stores = len(store_scores)
    print(f"answer_samples={len(answers)}")
    print(f"submission_samples={len(submissions)}")
    print(f"stores={n_stores}")
    print(f"missing_submission_samples={missing}")
    print(f"extra_submission_samples={extra}")
    print(f"acceptance_rate={sum(x[0] for x in store_scores) / n_stores:.6f}")
    print(f"hit_rate={sum(x[1] for x in store_scores) / n_stores:.6f}")
    print(f"f1={sum(x[2] for x in store_scores) / n_stores:.6f}")


if __name__ == "__main__":
    main()
