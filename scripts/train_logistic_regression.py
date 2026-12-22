"""Train and evaluate a baseline Logistic Regression churn model."""

from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_INPUT = PROJECT_ROOT / "data" / "processed" / "train_logistic_scaled.csv"
TEST_INPUT = PROJECT_ROOT / "data" / "processed" / "test_logistic_scaled.csv"
METRICS_OUTPUT = PROJECT_ROOT / "results" / "metrics" / "logistic_regression_metrics.csv"
TARGET_COLUMN = "Churned"
RANDOM_STATE = 42


def load_split(path):
    """Load features and labels, checking that the prepared file is usable."""
    if not path.is_file():
        raise FileNotFoundError(f"Prepared data file not found: {path}")

    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"{path.name} does not contain {TARGET_COLUMN}.")
    if frame.isna().any().any():
        raise ValueError(f"{path.name} contains missing values.")

    features = frame.drop(columns=[TARGET_COLUMN])
    non_numeric = features.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(
            f"{path.name} has non-numeric model features: " + ", ".join(non_numeric)
        )
    return features, frame[TARGET_COLUMN]


def main():
    X_train, y_train = load_split(TRAIN_INPUT)
    X_test, y_test = load_split(TEST_INPUT)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and test feature columns do not match.")
    if y_train.nunique() != 2 or set(y_train.unique()) != set(y_test.unique()):
        raise ValueError("This script expects the same two churn classes in both splits.")

    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)

    fit_start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - fit_start

    predict_start = perf_counter()
    predictions = model.predict(X_test)
    positive_probabilities = model.predict_proba(X_test)[:, 1]
    predict_seconds = perf_counter() - predict_start

    positive_class = model.classes_[1]
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        y_test, predictions, labels=model.classes_
    ).ravel()
    metrics = {
        "model": "Logistic Regression",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "positive_class": str(positive_class),
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, pos_label=positive_class, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, pos_label=positive_class, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, pos_label=positive_class, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, positive_probabilities),
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "fit_time_seconds": fit_seconds,
        "prediction_time_seconds": predict_seconds,
    }

    METRICS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(METRICS_OUTPUT, index=False)
    print(f"Logistic Regression metrics saved to: {METRICS_OUTPUT}")
    print(pd.DataFrame([metrics]).to_string(index=False))


if __name__ == "__main__":
    main()
