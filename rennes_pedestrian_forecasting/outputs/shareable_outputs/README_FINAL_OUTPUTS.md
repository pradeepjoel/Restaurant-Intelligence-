# Final Shareable Rennes Pedestrian Forecasting Outputs

## What This Project Is

This project forecasts Rennes pedestrian counts using Eco-counter data. The target is pedestrian footfall by counter, date, and time-of-day bucket.

## What The Model Forecasts

- Target variable: `pedestrian_count`
- Entity: `counter_id + hour_bucket`
- Prediction time: previous day at 23:59
- Forecast horizon: 1 day ahead

## Point-In-Time / Vintage Logic

Point-in-time means the model only uses information that would have been available at prediction time. This matters because pedestrian counts can be published after the day they describe. The pipeline checks live API freshness and uses publication delay to create safe lag and rolling features.

Safe features include:

- `pedestrian_lag_safe_7d`
- `pedestrian_lag_safe_14d`
- `pedestrian_rolling_safe_7d`
- `pedestrian_rolling_safe_28d`

## Files Included

- `final_pedestrian_vintage_dataset_readable.csv`: main model dataset, reordered for readability.
- `final_pedestrian_predictions_readable.csv`: cleaned prediction table with `actual`, `prediction`, `absolute_error`, and `percentage_error` columns.
- `final_pedestrian_model_metrics_readable.csv`: combined metrics from baseline, CV, and final evaluation, sorted by evaluation importance.
- `final_selected_features_readable.csv`: selected features and coefficients where available.
- `final_data_dictionary.csv`: column-level dictionary for the readable dataset.
- `shareable_outputs_validation_report.md`: validation checks proving rows/columns were preserved.

## Which File To Share First

Share `README_FINAL_OUTPUTS.md` first. Then share `final_pedestrian_vintage_dataset_readable.csv` and `final_pedestrian_model_metrics_readable.csv`.

## Current Best Model

Current best learned model: `random_forest` (MAE 36.86, RMSE 63.51, WAPE 0.1793, MAPE 28.5251, Bias -0.0034).

Final production-style predictions were read from:

- `pedestrian_final_evaluation_predictions.csv`

## Current Limitations

- The readable files are clean copies; they do not change model values.
- The target table is still based on the local CSV snapshot, while live API freshness is used for publication delay.
- Weather, holidays, events, and other external drivers are not yet included in the Rennes pedestrian table.
- Final production-style evaluation currently includes safe baselines; efficient daily or weekly learned-model retraining is the next improvement.

## Next Steps

- Build the target table directly from the live Rennes API.
- Add external demand drivers.
- Add efficient scheduled learned-model retraining.
- Add monitoring for freshness, drift, and forecast error.
