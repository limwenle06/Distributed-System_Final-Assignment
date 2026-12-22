"""Check the shared project and Python environment from an HTCondor worker."""

from pathlib import Path
import platform
import sys

import pandas
import sklearn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET = PROJECT_ROOT / "data" / "raw" / "ecommerce_customer_churn_dataset.csv"


def main():
    print(f"Worker host: {platform.node()}")
    print(f"Python: {sys.version.split()[0]}")
    print(f"pandas: {pandas.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"Project root visible: {PROJECT_ROOT}")
    print(f"Raw dataset visible: {RAW_DATASET.is_file()}")

    if not RAW_DATASET.is_file():
        raise FileNotFoundError(f"Raw dataset is not visible on the worker: {RAW_DATASET}")


if __name__ == "__main__":
    main()
