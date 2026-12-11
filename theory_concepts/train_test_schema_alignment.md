# Train vs. Holdout Schema Alignment & Leakage Prevention

## Why We Never Clean `holdout.csv` Alongside `train.csv`
1. **Zero Data Leakage:** Decisions like *"is `plan_status` constant?"*, *"what is the median of `customer_age`?"*, or *"what is the 99th percentile cap for `monthly_spend`?"* must be learned **exclusively from `train.csv`**. Touching `holdout.csv` during cleaning leaks test-set distribution information into training.
2. **Production Parity:** Real inference inputs arrive in the **raw schema** (`Unnamed: 0`, `Empty Notes`, `"$74.50"`, `"N/A"`), not pre-cleaned.

## What Happens to Dropped/Added Columns on `holdout.csv`?
- `holdout.csv` keeps all original raw columns untouched on disk.
- If you pass raw `holdout.csv` straight into a model trained on `train_approved.csv`, prediction **fails with a schema mismatch**:
  - Dropped train columns (`Unnamed: 0`, `Empty Notes`, `plan_status`) are still present as **unseen features** in `holdout.csv`.
  - Added train features (`customer_age_is_missing`, `monthly_spend_is_missing`) are **missing** from `holdout.csv`.
  - Column names (`" Customer Age "` vs. `customer_age`) and dtypes (`"$74.50"` vs. `float64`) do not match.

## How to Align `holdout.csv` Without Leakage (`.fit(train) -> .transform(holdout)`)
1. **Freeze Train Schema Decisions:** Record the exact column drops (e.g., `['Unnamed: 0', 'Empty Notes', 'plan_status']`), `snake_case` renames, parsing rules (`$`/`%`), and `{col}_is_missing` indicator list decided on `train.csv` — replay that **exact list** on `holdout.csv` (never re-check `nunique <= 1` on `holdout.csv`, or a 5-row test slice might accidentally drop a real feature!).
2. **Apply Fitted Statistics Only:** Impute missing values and cap outliers on `holdout.csv` using **train's** fitted medians/means/modes/quantiles (e.g., via `sklearn.pipeline.Pipeline` / `ColumnTransformer`), never recomputing medians on `holdout.csv`.
3. **Never Deduplicate/Drop Valid Test Rows:** Row deduplication applies to `train.csv`; `holdout.csv` keeps all valid evaluation rows intact.
