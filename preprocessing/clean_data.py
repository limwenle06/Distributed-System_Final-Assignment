"""Create a cleaned copy of the e-commerce churn CSV without changing raw data.

Cleaning rules approved for this project:
- Remove rows with Age greater than 122 (the source file has ages 150 and 200).
- Mark negative Total_Purchases as missing.
- Mark Cart_Abandonment_Rate and Discount_Usage_Rate values above 100 as missing.
- Mark Membership_Years as missing when it exceeds Age.
- Keep positive fractional Total_Purchases values and ages below 18 unchanged.

Existing missing values are preserved. The script writes a new file under
data/processed/ and never writes to the raw input file.
"""

import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "ecommerce_customer_churn_dataset.csv"
CLEANED_CSV = (
    PROJECT_ROOT / "data" / "processed" / "ecommerce_customer_churn_cleaned.csv"
)
MISSING_TOKENS = {"", "nan", "null", "none", "na", "n/a"}
REQUIRED_COLUMNS = {
    "Age",
    "Membership_Years",
    "Total_Purchases",
    "Cart_Abandonment_Rate",
    "Discount_Usage_Rate",
    "Churned",
}


def numeric_value(value):
    """Return a finite float, or None when the cell is missing/unparseable."""
    if value is None or value.strip().lower() in MISSING_TOKENS:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def main():
    if not RAW_CSV.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_CSV}")

    with RAW_CSV.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("The raw CSV has no header row.")
        missing_columns = REQUIRED_COLUMNS.difference(fieldnames)
        if missing_columns:
            raise ValueError(
                "The raw CSV is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )
        rows = list(reader)

    counts = {
        "age_rows_removed": 0,
        "negative_total_purchases_marked_missing": 0,
        "cart_abandonment_over_100_marked_missing": 0,
        "discount_usage_over_100_marked_missing": 0,
        "membership_years_over_age_marked_missing": 0,
    }
    cleaned_rows = []

    for row in rows:
        age = numeric_value(row.get("Age"))
        if age is not None and age > 122:
            counts["age_rows_removed"] += 1
            continue

        membership_years = numeric_value(row.get("Membership_Years"))
        if (
            age is not None
            and membership_years is not None
            and membership_years > age
        ):
            row["Membership_Years"] = ""
            counts["membership_years_over_age_marked_missing"] += 1

        total_purchases = numeric_value(row.get("Total_Purchases"))
        if total_purchases is not None and total_purchases < 0:
            row["Total_Purchases"] = ""
            counts["negative_total_purchases_marked_missing"] += 1

        cart_rate = numeric_value(row.get("Cart_Abandonment_Rate"))
        if cart_rate is not None and cart_rate > 100:
            row["Cart_Abandonment_Rate"] = ""
            counts["cart_abandonment_over_100_marked_missing"] += 1

        discount_rate = numeric_value(row.get("Discount_Usage_Rate"))
        if discount_rate is not None and discount_rate > 100:
            row["Discount_Usage_Rate"] = ""
            counts["discount_usage_over_100_marked_missing"] += 1

        cleaned_rows.append(row)

    CLEANED_CSV.parent.mkdir(parents=True, exist_ok=True)
    with CLEANED_CSV.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    print(f"Input rows: {len(rows)}")
    print(f"Cleaned rows: {len(cleaned_rows)}")
    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"Cleaned copy saved to: {CLEANED_CSV}")
    print("Positive fractional Total_Purchases values were preserved.")
    print("The raw CSV was not modified.")


if __name__ == "__main__":
    main()
