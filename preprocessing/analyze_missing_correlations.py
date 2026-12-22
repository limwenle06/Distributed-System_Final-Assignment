"""Report the strongest numeric correlations for missing-value features.

The analysis uses the training split only, excludes the Churned target, and
uses pairwise complete observations. It reports the strongest absolute Pearson
correlation for each numeric feature that has missing values in the training
split. This is a diagnostic, not an imputation step; KNN should use several
appropriate scaled numerical features rather than only one correlated feature.

Only Python's standard library is required.
"""

import csv
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
REPORT_CSV = (
    PROJECT_ROOT / "results" / "comparison" / "missing_feature_correlations.csv"
)
TARGET_COLUMN = "Churned"
MISSING_TOKENS = {"", "nan", "null", "none", "na", "n/a"}

NUMERIC_FEATURES = [
    "Age",
    "Membership_Years",
    "Login_Frequency",
    "Session_Duration_Avg",
    "Pages_Per_Session",
    "Cart_Abandonment_Rate",
    "Wishlist_Items",
    "Total_Purchases",
    "Average_Order_Value",
    "Days_Since_Last_Purchase",
    "Discount_Usage_Rate",
    "Returns_Rate",
    "Email_Open_Rate",
    "Customer_Service_Calls",
    "Product_Reviews_Written",
    "Social_Media_Engagement_Score",
    "Mobile_App_Usage",
    "Payment_Method_Diversity",
    "Lifetime_Value",
    "Credit_Balance",
]

KNN_FEATURES = {
    "Session_Duration_Avg",
    "Pages_Per_Session",
    "Cart_Abandonment_Rate",
    "Wishlist_Items",
    "Total_Purchases",
    "Email_Open_Rate",
    "Product_Reviews_Written",
    "Social_Media_Engagement_Score",
    "Mobile_App_Usage",
    "Credit_Balance",
}
MEDIAN_FEATURES = {
    "Age",
    "Days_Since_Last_Purchase",
    "Discount_Usage_Rate",
    "Returns_Rate",
    "Customer_Service_Calls",
    "Payment_Method_Diversity",
    "Membership_Years",
}


def numeric_value(value):
    """Parse a finite numeric cell; missing or invalid cells return None."""
    if value is None or value.strip().lower() in MISSING_TOKENS:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def pearson_correlation(rows, first_column, second_column):
    """Return Pearson r and the pair count using complete numeric pairs only."""
    pairs = []
    for row in rows:
        first = numeric_value(row.get(first_column))
        second = numeric_value(row.get(second_column))
        if first is not None and second is not None:
            pairs.append((first, second))

    if len(pairs) < 2:
        return None, len(pairs)

    first_mean = math.fsum(pair[0] for pair in pairs) / len(pairs)
    second_mean = math.fsum(pair[1] for pair in pairs) / len(pairs)
    first_squares = math.fsum((first - first_mean) ** 2 for first, _ in pairs)
    second_squares = math.fsum((second - second_mean) ** 2 for _, second in pairs)
    denominator = math.sqrt(first_squares * second_squares)
    if denominator == 0:
        return None, len(pairs)

    covariance_sum = math.fsum(
        (first - first_mean) * (second - second_mean) for first, second in pairs
    )
    return covariance_sum / denominator, len(pairs)


def imputation_group(feature):
    """Return the project's planned imputation group for a feature."""
    if feature in KNN_FEATURES:
        return "KNN planned"
    if feature in MEDIAN_FEATURES:
        return "Median planned"
    return "Not in planned groups"


def main():
    if not TRAIN_CSV.is_file():
        raise FileNotFoundError(
            f"Training split not found. Run split_dataset.py first: {TRAIN_CSV}"
        )

    with TRAIN_CSV.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    numeric_columns = [
        column
        for column in NUMERIC_FEATURES
        if column in fieldnames and column != TARGET_COLUMN
    ]
    missing_features = [
        column
        for column in numeric_columns
        if any(numeric_value(row.get(column)) is None for row in rows)
    ]

    report_rows = []
    for feature in missing_features:
        candidates = []
        for candidate in numeric_columns:
            if candidate == feature:
                continue
            correlation, pair_count = pearson_correlation(rows, feature, candidate)
            if correlation is not None:
                candidates.append((abs(correlation), candidate, correlation, pair_count))

        if candidates:
            best_abs, best_feature, best_r, pair_count = min(
                candidates, key=lambda item: (-item[0], item[1])
            )
        else:
            best_abs, best_feature, best_r, pair_count = None, "", None, 0

        report_rows.append(
            {
                "feature_with_missing_values": feature,
                "planned_imputation_group": imputation_group(feature),
                "missing_cells_in_training": sum(
                    numeric_value(row.get(feature)) is None for row in rows
                ),
                "best_correlated_numeric_feature": best_feature,
                "pearson_r": "" if best_r is None else f"{best_r:.6f}",
                "absolute_pearson_r": "" if best_abs is None else f"{best_abs:.6f}",
                "complete_pair_rows": pair_count,
            }
        )

    REPORT_CSV.parent.mkdir(parents=True, exist_ok=True)
    output_columns = [
        "feature_with_missing_values",
        "planned_imputation_group",
        "missing_cells_in_training",
        "best_correlated_numeric_feature",
        "pearson_r",
        "absolute_pearson_r",
        "complete_pair_rows",
    ]
    with REPORT_CSV.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=output_columns)
        writer.writeheader()
        writer.writerows(report_rows)

    print("Training-split Pearson correlation summary")
    print("Churned excluded; no imputation or scaling performed.")
    print(
        f"{'Missing feature':34} {'Group':23} {'Best related feature':34} "
        f"{'Pearson r':>10} {'Pair rows':>10}"
    )
    print("-" * 116)
    for row in report_rows:
        r_value = row["pearson_r"] or "N/A"
        related = row["best_correlated_numeric_feature"] or "N/A"
        print(
            f"{row['feature_with_missing_values']:34} "
            f"{row['planned_imputation_group']:23} "
            f"{related:34} {r_value:>10} "
            f"{row['complete_pair_rows']:>10}"
        )
    print(f"Correlation summary saved to: {REPORT_CSV}")
    print(
        "These strongest single-feature correlations are exploratory only; "
        "they do not replace KNN's use of multiple suitable numerical features."
    )


if __name__ == "__main__":
    main()
