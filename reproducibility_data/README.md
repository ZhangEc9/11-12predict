# Frozen-model reproducibility data

This directory contains the smallest data package used by the locked
November/December pipeline:

- `orders_minimal.csv.gz`: Jan–Oct order rows with only
  `order_date`, `customer_id`, `material_code`, `amount`, and `order_stat`.
  Negative amounts are retained because the November model uses historical
  return quantities.
- `customer_county.csv`: customer-to-county mapping only.  Raw coordinates are
  intentionally omitted because the frozen models use county, not latitude or
  longitude.
- `sku_detail_minimal.csv`: the mandatory/new-SKU flags used by the November
  candidate rule.
- `submission.csv`: the official customer/date submission template.

The loaders automatically prefer these files and fall back to the original
`TRAIN_01_10` files when a full local dataset is present.

