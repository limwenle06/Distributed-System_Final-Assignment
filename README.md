# Distributed E-commerce Churn Prediction

## Project structure

- `data/raw/` — original dataset; keep it unchanged.
- `data/processed/` — cleaned copy and un-imputed train/test split files.
- `preprocessing/` — cleaning, splitting, and missing-feature correlation scripts.
- `scripts/` — planned model training and evaluation scripts.
- `jobs/` — planned SLURM batch scripts for the four model runs.
- `models/` — saved trained models.
- `results/metrics/` — model evaluation metrics.
- `results/execution_times/` — experiment timing records.
- `results/comparison/` — model comparisons and the correlation summary.
- `logs/preprocessing/` and `logs/jobs/` — preprocessing and SLURM logs.
- `config/` — shared project configuration.
- `requirements.txt` — reserved for dependencies used by later project stages.

Expected raw dataset: `data/raw/ecommerce_customer_churn_dataset.csv`.

## Local Python environment

Create a project-local environment and install the listed packages into it.
The environment folder is ignored by Git; recreate it from `requirements.txt`
on another computer or cluster node.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use `python` from the activated environment, or call
`.venv\Scripts\python.exe` directly on Windows. On Ubuntu, the corresponding
interpreter path is `.venv/bin/python`.

## Cleaning, splitting, and correlation workflow

The current preprocessing scripts use only Python's standard library.
Run them in order from the project root:

```powershell
python preprocessing/clean_data.py
python preprocessing/split_dataset.py
python preprocessing/analyze_missing_correlations.py
python preprocessing/handle_missing_values.py
```

### Cleaning

`preprocessing/clean_data.py` reads the raw CSV and writes
`data/processed/ecommerce_customer_churn_cleaned.csv`. It removes rows with
`Age > 122`, marks negative `Total_Purchases` and percentage values above 100
in `Cart_Abandonment_Rate` or `Discount_Usage_Rate` as missing, and marks
`Membership_Years` as missing when it exceeds `Age`. It preserves existing
missing values, ages below 18, and positive fractional `Total_Purchases`
values. The raw CSV is not modified.

### Train/test split

`preprocessing/split_dataset.py` reads the cleaned CSV and creates a stratified
80/20 split using `Churned` and a fixed random seed of 42. It writes
`data/processed/train_split.csv` and `data/processed/test_split.csv`.
The split files retain missing values; this step does not impute or encode
features. The standard-library random sequence is reproducible but is not the
same row sequence as scikit-learn's `train_test_split` with `random_state=42`.

### Missing-feature correlation review

`preprocessing/analyze_missing_correlations.py` reads only the training split.
For each numeric feature with missing training values, it reports the numeric
feature with the strongest absolute Pearson correlation, the signed
correlation, and the number of complete row pairs used. `Churned` is excluded.
The report is written to
`results/comparison/missing_feature_correlations.csv` and printed to the
terminal. This is an exploratory relationship summary; it does not perform
KNN or median imputation. KNN should use multiple suitable numerical features.

### Missing-value imputation

`preprocessing/handle_missing_values.py` scales the ten approved KNN features
using a scaler fitted on the training split, then fits `KNNImputer` with five
neighbours on training data. It reuses that fitted imputer for train and test.
It separately fits median imputers for the seven approved median features,
including `Membership_Years`, using training data only. KNN values are returned
to their original units after imputation. The script preserves `Churned` as a
label and writes `data/processed/train_processed.csv` and
`data/processed/test_processed.csv`.

## Later project workflow

1. Fit approved imputers and preprocessing transformations on training data
   only, then transform the test data with those fitted transformations.
2. Encode categorical features and scale numerical features where needed.
3. Train and evaluate Logistic Regression, Decision Tree, Random Forest, and
   Gradient Boosting using consistent splits.
4. Run approved experiments through SLURM and record metrics, timings, and
   observations.

Model training, categorical encoding, and SLURM jobs are not implemented by
the current scripts.
