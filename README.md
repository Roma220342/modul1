# Data Project — Variant 04 (Regression + Residuals Plot)

## Task
Predict `salary` from employee features (regression).

**Variant 04 feature:** save a residuals plot (`matplotlib`) to
`artifacts/run_<id>/reports/residuals.png`.

## Setup

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python run.py --config configs/config.yaml
```

or with Make:

```bash
make run
```

## Outputs

```
logs/run_<id>.log
artifacts/run_<id>/
  models/model.joblib
  metrics/metrics.json
  predictions/predictions.csv
  reports/report.md
  reports/residuals.png      ← Variant 04 feature
  reports/config_snapshot.yaml
```

## Dataset columns

| Column     | Type        | Description              |
|------------|-------------|--------------------------|
| age        | numeric     | Age of employee          |
| experience | numeric     | Years of experience      |
| hours_week | numeric     | Hours worked per week    |
| education  | categorical | highschool/bachelor/…    |
| city       | categorical | Kyiv/Lviv/Kharkiv/Odesa  |
| salary     | target      | Monthly salary (UAH)     |
