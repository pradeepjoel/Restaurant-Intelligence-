# Rennes pedestrian forecasting methodology summary

## Target

The forecasting target is `pedestrian_count`, derived from Rennes Eco-counter `counts`.

The forecast entity is:

- `counter_id`
- `hour_bucket`

The modeling grain is one row per counter, date, and hour bucket.

## Prediction Time And Horizon

- Prediction time: `previous_day_23_59`
- Forecast horizon: `1` day
- Retraining frequency: daily

This means a forecast for a date should only use information available before that date starts.

## Point-In-Time And Vintage Logic

The pipeline checks the Rennes OpenDataSoft live API freshness before creating vintage features. The latest live API check showed:

- Raw latest-date delay: `0` days
- Latest complete-day delay: `1` day
- Publication delay used in the vintage table: `1` day

Current-day actual pedestrian counts are never used as features. Rolling features use only source dates that would already be available before the prediction date.

## Safe Lag Features

Unsafe short lag columns were removed:

- `pedestrian_lag_1d`
- `pedestrian_lag_2d`
- `pedestrian_lag_3d`
- old generic `pedestrian_lag_7d`
- old generic rolling columns

The current vintage dataset uses explicitly safe feature names:

- `pedestrian_lag_safe_7d`
- `pedestrian_lag_safe_14d`
- `pedestrian_rolling_safe_7d`
- `pedestrian_rolling_safe_28d`

## Splits

The split strategy is chronological:

- Training: `2014-11-06` to `2023-01-23`
- Validation: `2023-01-24` to `2024-01-23`
- Evaluation: `2024-01-24` to `2026-05-17`

Feature selection uses the training split only. The evaluation period is held out.

## Walk-Forward CV

Walk-forward cross-validation uses 5 folds inside the validation period. Each fold:

- trains only on rows before the validation block,
- selects features using training rows only,
- fits preprocessing on training rows only,
- predicts the validation block.

Average validation CV metrics:

| model | MAE | RMSE | WAPE | MAPE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| lag_safe_7d_baseline | 61.24 | 110.42 | 0.281 | 33.13 | -0.001 |
| random_forest | 56.73 | 97.16 | 0.258 | 30.46 | 0.024 |
| xgboost | 57.20 | 96.46 | 0.260 | 31.76 | 0.011 |

## Feature Selection

The feature-selection pipeline uses:

- numeric features only,
- Pearson correlation threshold `0.95`,
- Spearman correlation threshold `0.95`,
- Elastic Net with Optuna on the training period.

Elastic Net selected 11 non-zero features. The strongest selected features are the safe rolling and lag features.

## Final Evaluation

The final production-style evaluation simulates each evaluation day:

- train using rows before that day,
- predict that day,
- never use future rows.

Final evaluation metrics:

| model | rows | MAE | RMSE | WAPE | MAPE | Bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lag_safe_7d_with_training_median_fallback | 8,272 | 47.24 | 84.62 | 0.230 | 32.52 | -0.001 |
| historical_group_median_daily_retrain | 8,272 | 66.62 | 101.52 | 0.324 | 48.73 | -0.078 |

## Current Best Model

The best learned model in the baseline holdout report is Random Forest:

- Evaluation MAE: `36.86`
- Evaluation RMSE: `63.51`
- Evaluation WAPE: `0.179`
- Evaluation MAPE: `28.53`
- Evaluation Bias: `-0.003`

The final day-by-day production artifact currently uses fast safe baselines. The next production step is to add a scheduled learned-model retraining path that is efficient enough for daily simulation.

## Current Limitations

- The local CSV snapshot is older than the live API; live freshness should be run before refreshing vintage features.
- Some older rows have missing counter names and coordinates.
- The final production-style daily evaluation currently avoids expensive daily Random Forest retraining.
- The dataset has only a small number of counters, so location-level generalization is limited.
- External demand drivers such as weather, events, holidays, roadworks, and school calendars have not yet been joined into the pedestrian target table.

## Next Steps

- Add live API extraction into the target-table refresh, not only freshness checks.
- Add weather, holidays, school vacations, and local events for Rennes.
- Implement efficient scheduled retraining for the current best learned model.
- Track source extraction timestamps and data vintages for every refresh.
- Add prediction intervals and monitoring for production drift.
