# Distributed E-commerce Churn Prediction

## Project structure

- `data/raw/` — original dataset; keep it unchanged.
- `data/processed/` — cleaned, split, imputed, encoded, and model-ready CSV files.
- `preprocessing/` — data cleaning, splitting, imputation, encoding, and scaling scripts.
- `scripts/` — model training/evaluation scripts and a cluster preflight check.
- `jobs/htcondor/` — HTCondor submit descriptions for preflight, preprocessing, and model jobs.
- `dag/` — DAGMan workflow describing job dependencies and parallel model runs.
- `models/` — reserved for saved trained models; the current scripts do not save model objects.
- `results/metrics/` — model evaluation metrics.
- `results/execution_times/` — experiment timing records.
- `results/comparison/` — model comparisons and the correlation summary.
- `logs/preprocessing/` and `logs/jobs/htcondor/` — preprocessing and cluster job logs.
- `config/` — shared project configuration.
- `requirements.txt` — Python packages used by preprocessing and later project stages.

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

## Preprocessing workflow

Run these scripts in order from the project root:

```powershell
python preprocessing/clean_data.py
python preprocessing/split_dataset.py
python preprocessing/analyze_missing_correlations.py
python preprocessing/handle_missing_values.py
python preprocessing/encode_and_scale.py
```

Cleaning, splitting, and correlation use Python's standard library. Imputation,
encoding, and scaling use pandas and scikit-learn from `requirements.txt`.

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

### Encoding and scaling

`preprocessing/encode_and_scale.py` reads the two imputed split files. It
one-hot encodes `Gender`, `Country`, `City`, and `Signup_Quarter`. The encoder
learns its categories from the training split only; an unfamiliar test category
is safely represented as all zeros for that category group. The script keeps
`Churned` as the label and does not transform it.

The script writes four files:

- `train_encoded.csv` and `test_encoded.csv` keep numeric feature values in
  their original units. These are prepared for Decision Tree, Random Forest,
  and Gradient Boosting.
- `train_logistic_scaled.csv` and `test_logistic_scaled.csv` standardize the
  numeric features. The scaler is fitted on training data only and reused on
  test data. One-hot columns stay as 0/1. These are prepared for Logistic
  Regression.

Both pairs keep matching feature columns and their original row counts. This
step prepares the inputs; it does not train any models.

## Later project workflow

1. Run each model script on its matching prepared train/test files.
2. Compare the saved model metrics and decide whether tuning is needed.
3. Run the workflow through HTCondor DAGMan and record metrics, timings, and
   observations.

### Separate model scripts

Each model has its own script. Logistic Regression reads the scaled files;
Decision Tree, Random Forest, and Gradient Boosting read the encoded files.
Each script trains on its training file, evaluates against its test file, and
writes a metrics CSV under `results/metrics/`. The metrics include accuracy,
precision, recall, F1 score, ROC AUC, confusion-matrix counts, and run times.

The baseline scripts have been run on 39,984 training rows and 9,996 test
rows. Each model's scores and run times are saved in its own CSV under
`results/metrics/`. These are baseline results; hyperparameter tuning has not
been done.

## HTCondor cluster workflow

The project is prepared for the existing HTCondor cluster described in the
Windows handover guide. Place the project at `/mnt/shared/churn/ecommerce-churn` on the shared
filesystem. The submit files use the cluster's shared Python environment at
`/opt/venv/bin/python` and set `should_transfer_files = NO`, because the worker
nodes can read the project from shared storage.

`dag/churn_workflow.dag` runs cleaning before splitting. After the split,
correlation analysis and imputation can run in parallel. Encoding/scaling
starts after imputation; the four model jobs start after encoding/scaling and
can then run in parallel. Their HTCondor standard output,
error, and event logs are written under `logs/jobs/htcondor/`; model metrics
remain under `results/metrics/`.

After connecting to the active cluster, go to the project root and check the
pool and shared mount. Then submit the small preflight job first:

```bash
cd /mnt/shared/churn/ecommerce-churn
condor_status
df -h /mnt/shared
condor_submit jobs/htcondor/smoke_test.sub
```

Check its output under `logs/jobs/htcondor/`. It should show the worker name,
Python and package versions, and that the raw dataset is visible. It does not
read or modify the dataset. If the preflight succeeds, submit the full DAG:

```bash
condor_submit_dag dag/churn_workflow.dag
```

These job files are prepared locally. They have not been submitted to or run on
the cluster.
