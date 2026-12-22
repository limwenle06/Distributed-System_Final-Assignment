"""Make a reproducible, stratified 80/20 split of the cleaned CSV.

This script uses only Python's standard library. It keeps the existing missing
values, does not impute or encode features, and never includes Churned in an
imputation operation. Rows are stratified by the original Churned labels.
"""

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_CSV = (
    PROJECT_ROOT / "data" / "processed" / "ecommerce_customer_churn_cleaned.csv"
)
TRAIN_CSV = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
TEST_CSV = PROJECT_ROOT / "data" / "processed" / "test_split.csv"
TARGET_COLUMN = "Churned"
TRAIN_FRACTION = 0.80
TEST_FRACTION = 1.0 - TRAIN_FRACTION
RANDOM_STATE = 42


def write_rows(path, fieldnames, rows):
    """Write rows in the supplied order, keeping all columns and labels."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not CLEANED_CSV.is_file():
        raise FileNotFoundError(
            f"Cleaned CSV not found. Run clean_data.py first: {CLEANED_CSV}"
        )

    with CLEANED_CSV.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        if not fieldnames or TARGET_COLUMN not in fieldnames:
            raise ValueError(f"The cleaned CSV must contain {TARGET_COLUMN}.")
        rows = list(reader)

    if not rows:
        raise ValueError("The cleaned CSV contains no data rows.")
    if any(not (row.get(TARGET_COLUMN) or "").strip() for row in rows):
        raise ValueError("Churned has missing labels; stratified splitting cannot proceed.")

    strata = defaultdict(list)
    for index, row in enumerate(rows):
        strata[row[TARGET_COLUMN]].append(index)
    if len(strata) < 2:
        raise ValueError("Stratification requires at least two target classes.")

    requested_test_rows = round(len(rows) * TEST_FRACTION)
    exact_allocations = {
        label: len(indices) * TEST_FRACTION for label, indices in strata.items()
    }
    test_counts = {
        label: math.floor(exact_count)
        for label, exact_count in exact_allocations.items()
    }
    remaining = requested_test_rows - sum(test_counts.values())
    remainder_order = sorted(
        strata,
        key=lambda label: (
            -(exact_allocations[label] - test_counts[label]),
            label,
        ),
    )
    for label in remainder_order[:remaining]:
        test_counts[label] += 1

    rng = random.Random(RANDOM_STATE)
    train_indices = []
    test_indices = []
    for label in sorted(strata):
        class_indices = list(strata[label])
        rng.shuffle(class_indices)
        class_test_count = test_counts[label]
        test_indices.extend(class_indices[:class_test_count])
        train_indices.extend(class_indices[class_test_count:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    train_rows = [rows[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]

    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_rows(TRAIN_CSV, fieldnames, train_rows)
    write_rows(TEST_CSV, fieldnames, test_rows)

    print(f"Input rows: {len(rows)}")
    print(f"Training rows ({TRAIN_FRACTION:.0%}): {len(train_rows)}")
    print(f"Test rows ({TEST_FRACTION:.0%}): {len(test_rows)}")
    print(f"Random seed: {RANDOM_STATE}")
    print(f"Full target counts: {dict(sorted(Counter(r[TARGET_COLUMN] for r in rows).items()))}")
    print(f"Training target counts: {dict(sorted(Counter(r[TARGET_COLUMN] for r in train_rows).items()))}")
    print(f"Test target counts: {dict(sorted(Counter(r[TARGET_COLUMN] for r in test_rows).items()))}")
    print(f"Training split saved to: {TRAIN_CSV}")
    print(f"Test split saved to: {TEST_CSV}")
    print("Missing values are preserved; no imputation or encoding was performed.")


if __name__ == "__main__":
    main()
