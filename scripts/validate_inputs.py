"""Cheap input checks; does not load the full orders fact table."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_contract import validate_orders_header, validate_submission_template


def main() -> int:
    train = ROOT / "TRAIN_01_10"
    validate_orders_header(train / "orders.csv")
    frame = validate_submission_template(train / "submission.csv")
    print(f"submission rows: {len(frame)}")
    print(f"submission keys: {frame['customer_id'].nunique()} customers / {frame['recommend_date'].nunique()} dates")
    print("input validation: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
