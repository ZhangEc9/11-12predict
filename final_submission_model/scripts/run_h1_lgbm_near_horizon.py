"""Dedicated entry point for the November (model 1) near-horizon experiment.

Model 3 remains in ``generate_lgbm_december.py`` and its far-horizon training
code is not changed by this entry point.
"""

from run_lgbm_near_horizon import main


if __name__ == "__main__":
    raise SystemExit(main())
