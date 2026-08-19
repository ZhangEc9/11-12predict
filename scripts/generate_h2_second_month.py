"""Reserved entry point for the December-only (32-62 day) recommendation model.

This file deliberately has no recommendation logic yet.  It exists so the
future December model can be developed and frozen without modifying either
the November fixed-K=8 model or the shared two-month model.
"""

from __future__ import annotations


def main() -> int:
    print(
        "December-only model placeholder. Do not use this file for submission yet. "
        "It will be trained/tuned only against historical horizon_days 32-62 backtests."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
