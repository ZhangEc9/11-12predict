"""Freeze the current dynamic-K submission and its metadata without changing it."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
FROZEN = OUTPUT / "frozen_dynamic_k_v3_baseline"
FILES = ["submission.csv", "prediction_confidence.csv"]
REPORT = ROOT / "reports" / "forecast_report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    FROZEN.mkdir(parents=True, exist_ok=True)
    manifest = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "source_files": {},
        "rule": "copy only; no training, scoring, or transformation",
    }
    for name in FILES:
        source = OUTPUT / name
        if not source.exists():
            raise FileNotFoundError(source)
        target = FROZEN / name
        shutil.copy2(source, target)
        manifest["source_files"][name] = {
            "source": str(source.relative_to(ROOT)),
            "frozen": str(target.relative_to(ROOT)),
            "bytes": target.stat().st_size,
            "sha256": sha256(target),
        }
    if REPORT.exists():
        shutil.copy2(REPORT, FROZEN / "forecast_report.json")
        manifest["forecast_report"] = str((FROZEN / "forecast_report.json").relative_to(ROOT))
    (FROZEN / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
