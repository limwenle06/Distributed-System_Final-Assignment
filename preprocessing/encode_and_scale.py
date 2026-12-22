"""One-hot encode categories and prepare scaled Logistic Regression inputs.

The encoder is fitted on train_processed.csv and reused on test_processed.csv.
Unknown test categories are safely ignored. Numeric features are not scaled in
the shared encoded outputs so tree models can use their original values. A
separate pair of Logistic Regression outputs scales numeric features with a
StandardScaler fitted on training data; one-hot columns remain 0/1. Churned is
preserved as the target and is never passed to the encoder or scaler.
"""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_INPUT = PROJECT_ROOT / "data" / "processed" / "train_processed.csv"
TEST_INPUT = PROJECT_ROOT / "data" / "processed" / "test_processed.csv"
TRAIN_ENCODED_OUTPUT = PROJECT_ROOT / "data" / "processed" / "train_encoded.csv"
TEST_ENCODED_OUTPUT = PROJECT_ROOT / "data" / "processed" / "test_encoded.csv"
TRAIN_LOGISTIC_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "train_logistic_scaled.csv"
)
TEST_LOGISTIC_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "test_logistic_scaled.csv"
)

TARGET_COLUMN = "Churned"
CATEGORICAL_FEATURES = ["Gender", "Country", "City", "Signup_Quarter"]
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


def load_processed_split(path):
    """Load a split and check the columns needed for transformation."""
    if not path.is_file():
        raise FileNotFoundError(f"Processed split not found: {path}")
    frame = pd.read_csv(path)
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: "
            + ", ".join(missing_columns)
        )
    if frame[required].isna().any().any():
        raise ValueError(
            f"{path.name} still has missing values in model input or target columns."
        )
    return frame


def make_encoded_frame(source, numeric_frame, encoded_categories, category_names):
    """Combine original numeric features, one-hot columns, and target label."""
    encoded_category_frame = pd.DataFrame(
        encoded_categories,
        columns=category_names,
        index=source.index,
    )
    return pd.concat(
        [numeric_frame[NUMERIC_FEATURES], encoded_category_frame, source[[TARGET_COLUMN]]],
        axis=1,
    )


def main():
    train = load_processed_split(TRAIN_INPUT)
    test = load_processed_split(TEST_INPUT)
    if list(train.columns) != list(test.columns):
        raise ValueError("Training and test input columns do not match.")

    train_target = train[TARGET_COLUMN].copy()
    test_target = test[TARGET_COLUMN].copy()

    # Learn category columns from training data only; ignore unseen test values.
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_categories = encoder.fit_transform(train[CATEGORICAL_FEATURES])
    test_categories = encoder.transform(test[CATEGORICAL_FEATURES])
    category_names = encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()

    train_encoded = make_encoded_frame(
        train, train[NUMERIC_FEATURES], train_categories, category_names
    )
    test_encoded = make_encoded_frame(
        test, test[NUMERIC_FEATURES], test_categories, category_names
    )

    # Scale numeric columns for Logistic Regression only; keep one-hot flags 0/1.
    scaler = StandardScaler()
    train_scaled_numeric = pd.DataFrame(
        scaler.fit_transform(train[NUMERIC_FEATURES]),
        columns=NUMERIC_FEATURES,
        index=train.index,
    )
    test_scaled_numeric = pd.DataFrame(
        scaler.transform(test[NUMERIC_FEATURES]),
        columns=NUMERIC_FEATURES,
        index=test.index,
    )
    train_logistic = make_encoded_frame(
        train, train_scaled_numeric, train_categories, category_names
    )
    test_logistic = make_encoded_frame(
        test, test_scaled_numeric, test_categories, category_names
    )

    for name, output, expected_rows, target_before in [
        ("train_encoded", train_encoded, len(train), train_target),
        ("test_encoded", test_encoded, len(test), test_target),
        ("train_logistic_scaled", train_logistic, len(train), train_target),
        ("test_logistic_scaled", test_logistic, len(test), test_target),
    ]:
        if len(output) != expected_rows:
            raise ValueError(f"{name} changed the number of rows.")
        if not output[TARGET_COLUMN].equals(target_before):
            raise ValueError(f"{name} changed Churned target labels.")
        if output.drop(columns=[TARGET_COLUMN]).isna().any().any():
            raise ValueError(f"{name} still has missing model input values.")

    train_encoded.to_csv(TRAIN_ENCODED_OUTPUT, index=False)
    test_encoded.to_csv(TEST_ENCODED_OUTPUT, index=False)
    train_logistic.to_csv(TRAIN_LOGISTIC_OUTPUT, index=False)
    test_logistic.to_csv(TEST_LOGISTIC_OUTPUT, index=False)

    print(f"Categorical input columns: {', '.join(CATEGORICAL_FEATURES)}")
    print(f"One-hot columns created from training categories: {len(category_names)}")
    print(f"Numeric columns scaled for Logistic Regression: {len(NUMERIC_FEATURES)}")
    print(f"Training rows preserved: {len(train)}")
    print(f"Test rows preserved: {len(test)}")
    print(f"Tree-model training data saved to: {TRAIN_ENCODED_OUTPUT}")
    print(f"Tree-model test data saved to: {TEST_ENCODED_OUTPUT}")
    print(f"Logistic Regression training data saved to: {TRAIN_LOGISTIC_OUTPUT}")
    print(f"Logistic Regression test data saved to: {TEST_LOGISTIC_OUTPUT}")
    print("Encoder and scaler were fitted on training data only.")
    print("Churned labels were preserved and excluded from transformations.")


if __name__ == "__main__":
    main()
