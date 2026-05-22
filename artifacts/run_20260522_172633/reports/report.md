# Report: run_20260522_172633

## Project info
- Input      : data/raw/variant04.csv
- Task       : regression
- Target     : salary
- Num cols   : ['age', 'experience', 'hours_week']
- Cat cols   : ['education', 'city']
- Model      : linreg
- Seed       : 42
- Test size  : 0.2

## Metrics
- mae: 3430.1952
- rmse: 4209.9310
- r2: 0.9303

## Residuals summary (Variant 04 feature)
- mean residual : -724.10
- std residual  : 4147.19
- min residual  : -11857.41
- max residual  : 8868.23
- Plot saved    : artifacts\run_20260522_172633\reports\residuals.png

## Artifacts
- model.joblib   : artifacts\run_20260522_172633\models\model.joblib
- metrics.json   : artifacts\run_20260522_172633\metrics\metrics.json
- predictions.csv: artifacts\run_20260522_172633\predictions\predictions.csv
- residuals.png  : artifacts\run_20260522_172633\reports\residuals.png

## Notes (fill by student)
- Data quality, assumptions, and next steps.