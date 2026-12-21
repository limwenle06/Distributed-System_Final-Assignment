# Distributed E-commerce Churn Prediction

## Planned project structure

- `data/raw/` — original dataset location; keep the source dataset unchanged.
- `data/processed/` — processed training and test datasets.
- `preprocessing/` — data cleaning, missing-value handling, and splitting scripts.
- `scripts/` — model training and evaluation scripts.
- `jobs/` — SLURM batch scripts for the four planned model runs.
- `models/` — saved trained models.
- `results/metrics/` — model evaluation metrics.
- `results/execution_times/` — experiment timing records.
- `results/comparison/` — model and distributed-run comparisons.
- `logs/preprocessing/` and `logs/jobs/` — preprocessing and SLURM logs.
- `config/` — shared project configuration.
- `requirements.txt` — planned Python dependency list.

Expected raw dataset filename: `data/raw/ecommerce_customer_churn_dataset.csv`.

## Planned workflow

1. Inspect and clean the dataset while preserving the original.
2. Split into stratified training and test sets, then fit preprocessing on training data only.
3. Encode categorical features and apply model-appropriate scaling.
4. Train and evaluate Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting using consistent splits.
5. Run approved experiments through SLURM and record metrics, timings, and observations.

The Python and SLURM files are placeholders. No preprocessing, model training, or cluster jobs have been implemented or run.
