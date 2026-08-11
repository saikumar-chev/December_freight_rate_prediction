# Spotter Freight Rate Assessment

This workspace contains a reproducible solution for the assessment described in `freight-rate-ml-assessment.pdf`.

## Files

- `train-test.csv` is the labeled development set.
- `validation.csv` is the final prediction set with 12,000 `load_id` values.
- `december-chart-inputs.csv` is the fixed December chart input file.
- `score.py` validates the final prediction files and generates `scorer_results/candidate_december.png`.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run

Run the full pipeline from the project root:

```bash
python main.py
```

This will:

1. Explore and clean the labeled data.
2. Split the labeled set chronologically for validation.
3. Train and compare multiple regression models.
4. Retrain the best model on all labeled data.
5. Create `validation_predictions.csv`.
6. Create `data/december_chart_inputs.csv` with filled predictions.
7. Generate `report/assessment_report.pdf`.

## Score the submission files

After the pipeline finishes, validate the outputs with:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Output files

- `validation_predictions.csv`
- `data/december_chart_inputs.csv`
- `scorer_results/candidate_december.png`
- `report/assessment_report.pdf`

## Notes

- The target variable is `posted_rate`.
- The validation split uses a time-based cutoff so the holdout resembles future prediction conditions.
- The final model uses imputation, one-hot encoding, engineered route/date features, and a log-transformed target.