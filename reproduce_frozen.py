"""Verify and assemble the locked November/December submission.

This is the fast, deterministic reproduction path.  It does not retrain
LightGBM: the selected monthly predictions and model text files are versioned
artifacts, while the training scripts remain available for an expensive
from-data rebuild.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "final_submission_model"
ARTIFACTS = {
    PACKAGE / "monthly_predictions" / "submission_november_rule_w0p7_lgbm.csv": None,
    PACKAGE / "monthly_predictions" / "submission_december_far_rule_w0p4_lgbm.csv": None,
    PACKAGE / "models" / "lgbm_near_horizon_20251031.txt": None,
    PACKAGE / "models" / "lgbm_far_horizon_20251031.txt": None,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    missing = [str(path) for path in ARTIFACTS if not path.is_file()]
    if missing:
        raise SystemExit("Missing locked artifacts:\n" + "\n".join(missing))
    command = [sys.executable, str(PACKAGE / "assemble_submission.py")]
    subprocess.run(command, cwd=ROOT, check=True)
    output = PACKAGE / "outputs" / "submission_final.csv"
    print(f"Verified {output} ({output.stat().st_size:,} bytes)")
    for path in ARTIFACTS:
        print(f"{path.relative_to(ROOT)}\t{sha256(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

