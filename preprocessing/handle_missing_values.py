"""Impute approved numeric features using training-only fitted transformers.

Input files:
- data/processed/train_split.csv
- data/processed/test_split.csv

The ten KNN features are scaled using a StandardScaler fitted on the training
split, then imputed with KNNImputer (five neighbours). The seven median
features, including Membership_Years, are handled by a separate
SimpleImputer(strategy="median"). Both imputers are fitted on training data
only and reused to transform the test split. Churned is retained as a label
but is never passed to either imputer.

The KNN-scaled values are converted back to their original units after
imputation. The script writes new processed files and leaves the split inputs
and raw dataset unchanged.
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_INPUT = PROJECT_ROOT / "data" / "processed" / "train_split.csv"
TEST_INPUT = PROJECT_ROOT / "data" / "processed" / "test_split.csv"
TRAIN_OUTPUT = PROJECT_ROOT / "data" / "processed" / "train_processed.csv"
TEST_OUTPUT = PROJECT_ROOT / "data" / "processed" / "test_processed.csv"
TARGET_COLUMN = "Churned"
KNN_NEIGHBORS = 5

KNN_FEATURES = [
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
]

MEDIAN_FEATURES = [
    "Age",
    "Days_Since_Last_Purchase",
    "Discount_Usage_Rate",
    "Returns_Rate",
    "Customer_Service_Calls",
    "Payment_Method_Diversity",
    "Membership_Years",
]


def load_split(path):
    """Load a split and confirm that inputs needed for imputation are valid."""
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")

    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"{path.name} does not contain {TARGET_COLUMN}.")

    required = KNN_FEATURES + MEDIAN_FEATURES
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing imputation columns: "
            + ", ".join(missing_columns)
        )

    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="raise")

    if frame[TARGET_COLUMN].isna().any():
        raise ValueError(f"{TARGET_COLUMN} has missing labels in {path.name}.")

    return frame


def missing_count(frame, columns):
    """Count missing cells in the requested columns."""
    return int(frame[columns].isna().sum().sum())


def main():
    overlap = set(KNN_FEATURES).intersection(MEDIAN_FEATURES)
    if overlap:
        raise ValueError(f"Features appear in both imputation groups: {sorted(overlap)}")
    if TARGET_COLUMN in KNN_FEATURES or TARGET_COLUMN in MEDIAN_FEATURES:
        raise ValueError(f"{TARGET_COLUMN} must not be imputed as an input feature.")

    train = load_split(TRAIN_INPUT)
    test = load_split(TEST_INPUT)
    if list(train.columns) != list(test.columns):
        raise ValueError("Training and test split columns do not match.")

    train_target_before = train[TARGET_COLUMN].copy()
    test_target_before = test[TARGET_COLUMN].copy()
    feature_columns = KNN_FEATURES + MEDIAN_FEATURES
    train_missing_before = missing_count(train, feature_columns)
    test_missing_before = missing_count(test, feature_columns)

    # Fit scaling only on training rows. NaNs remain missing for KNNImputer.
    knn_scaler = StandardScaler()
    train_knn_scaled = knn_scaler.fit_transform(train[KNN_FEATURES])
    test_knn_scaled = knn_scaler.transform(test[KNN_FEATURES])

    # Fit KNN on the scaled training rows, then reuse it for both splits.
    knn_imputer = KNNImputer(n_neighbors=KNN_NEIGHBORS)
    train_knn_filled_scaled = knn_imputer.fit_transform(train_knn_scaled)
    test_knn_filled_scaled = knn_imputer.transform(test_knn_scaled)

    if train_knn_filled_scaled.shape[1] != len(KNN_FEATURES):
        raise ValueError("KNN imputation changed the training feature count.")
    if test_knn_filled_scaled.shape[1] != len(KNN_FEATURES):
        raise ValueError("KNN imputation changed the test feature count.")

    # Return KNN features to their original units for later model-specific scaling.
    train_knn_filled = knn_scaler.inverse_transform(train_knn_filled_scaled)
    test_knn_filled = knn_scaler.inverse_transform(test_knn_filled_scaled)

    # Median values are learned from training rows only and reused on the test set.
    median_imputer = SimpleImputer(strategy="median")
    train_median_filled = median_imputer.fit_transform(train[MEDIAN_FEATURES])
    test_median_filled = median_imputer.transform(test[MEDIAN_FEATURES])

    train_processed = train.copy()
    test_processed = test.copy()
    train_processed.loc[:, KNN_FEATURES] = train_knn_filled
    test_processed.loc[:, KNN_FEATURES] = test_knn_filled
    train_processed.loc[:, MEDIAN_FEATURES] = train_median_filled
    test_processed.loc[:, MEDIAN_FEATURES] = test_median_filled

    if not train_processed[TARGET_COLUMN].equals(train_target_before):
        raise ValueError("Training target labels changed during imputation.")
    if not test_processed[TARGET_COLUMN].equals(test_target_before):
        raise ValueError("Test target labels changed during imputation.")
    if train_processed[feature_columns].isna().any().any():
        raise ValueError("Selected training features still contain missing values.")
    if test_processed[feature_columns].isna().any().any():
        raise ValueError("Selected test features still contain missing values.")

    TRAIN_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    train_processed.to_csv(TRAIN_OUTPUT, index=False)
    test_processed.to_csv(TEST_OUTPUT, index=False)

    print(f"KNN features ({len(KNN_FEATURES)}): {', '.join(KNN_FEATURES)}")
    print(f"Median features ({len(MEDIAN_FEATURES)}): {', '.join(MEDIAN_FEATURES)}")
    print(f"KNN neighbours: {KNN_NEIGHBORS}")
    print(f"Training missing cells before imputation: {train_missing_before}")
    print(f"Test missing cells before imputation: {test_missing_before}")
    print(f"Training rows preserved: {len(train_processed)}")
    print(f"Test rows preserved: {len(test_processed)}")
    print(f"Processed training data saved to: {TRAIN_OUTPUT}")
    print(f"Processed test data saved to: {TEST_OUTPUT}")
    print("Imputers and KNN scaling were fitted on training data only.")
    print("Churned labels were preserved and excluded from imputation.")


if __name__ == "__main__":
    main()
