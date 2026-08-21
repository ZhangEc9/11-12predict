"""Centralized data locations for the frozen November/December package.

The public reproducibility bundle stores a reduced, compressed order file and
only the metadata consumed by the frozen models.  A checkout that also has the
original TRAIN_01_10 directory continues to work unchanged.
"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = PROJECT_ROOT / "TRAIN_01_10"
REPRO_DIR = PROJECT_ROOT / "reproducibility_data"


def _choose(repro_name: str, original_name: str) -> Path:
    repro = REPRO_DIR / repro_name
    return repro if repro.is_file() else TRAIN_DIR / original_name


ORDERS_PATH = _choose("orders_minimal.csv.gz", "orders.csv")
COUNTY_PATH = _choose("customer_county.csv", "opt.customers_coordinates.csv")
SKU_DETAIL_PATH = _choose("sku_detail_minimal.csv", "opt.sku_detail.csv")
SUBMISSION_TEMPLATE_PATH = _choose("submission.csv", "submission.csv")

