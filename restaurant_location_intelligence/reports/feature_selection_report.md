# Feature selection preparation report

Generated at 2026-05-20 13:20 UTC.

## Inputs

- Input file: `restaurant_daily_context_features_model_safe.csv`
- Input rows: 3,932
- Input columns: 89
- Restaurant count: 2
- Date range: 2021-01-01 to 2026-05-20
- Duplicate `restaurant_id + dt` rows: 0

## Forecast-safe input

- Output: `feature_selection_input_forecast_safe.csv`
- Forecast-safe columns kept: 80
- High leakage features excluded: 6

High leakage excluded features:

- `weather_precipitation_sum`
- `weather_relative_humidity_mean`
- `weather_temperature_max`
- `weather_temperature_mean`
- `weather_temperature_min`
- `weather_wind_speed_mean`

## Point-in-time checks

- Registry output: `point_in_time_feature_registry.csv`
- Static features are safe only when the source snapshot existed before the prediction time.
- Events are conditional because the current table does not yet include per-event `published_at` or `extracted_at` timestamps.
- Actual observed weather is not safe for future forecasts unless replaced by weather forecasts.

## Correlation selection

- Pearson high-correlation pairs: 1,541
- Spearman high-correlation pairs: 1,541
- Threshold: 0.95

## Elastic Net

- Target column found: none
- Elastic Net status: skipped
- Detail: skipped_missing_target

Supervised feature selection needs a real demand target such as sales, orders, revenue, demand, or footfall. No target was faked.

## Next steps

- Add a real demand target column.
- Add source vintage timestamps, especially for events and any future footfall data.
- Replace actual observed weather with forecast weather for future inference.
- Re-run this script, then run supervised Elastic Net selection.
