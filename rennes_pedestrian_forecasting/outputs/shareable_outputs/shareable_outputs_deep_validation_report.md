# Shareable Outputs Deep Validation Report

## PASS / WARNING / FAIL Summary

| status | count |
| --- | --- |
| PASS | 64 |

## File Existence Status

| section | check | status | details |
| --- | --- | --- | --- |
| file_existence | README_FINAL_OUTPUTS.md exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/README_FINAL_OUTPUTS.md |
| file_existence | final_pedestrian_vintage_dataset_readable.csv exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/final_pedestrian_vintage_dataset_readable.csv |
| file_existence | final_pedestrian_predictions_readable.csv exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/final_pedestrian_predictions_readable.csv |
| file_existence | final_pedestrian_model_metrics_readable.csv exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/final_pedestrian_model_metrics_readable.csv |
| file_existence | final_selected_features_readable.csv exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/final_selected_features_readable.csv |
| file_existence | final_data_dictionary.csv exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/final_data_dictionary.csv |
| file_existence | shareable_outputs_validation_report.md exists | PASS | /Users/pattern115/Desktop/resturant-location-intelligence/shareable_outputs/shareable_outputs_validation_report.md |

## Dataset Validation

| section | check | status | details |
| --- | --- | --- | --- |
| dataset | row count is 43,559 | PASS | rows=43,559 |
| dataset | column count is 24 | PASS | columns=24 |
| dataset | no duplicate counter_id + dt + hour_bucket | PASS | duplicates=0 |
| dataset | counter_id exists | PASS | columns include counter_id |
| dataset | dt exists | PASS | columns include dt |
| dataset | hour_bucket exists | PASS | columns include hour_bucket |
| dataset | pedestrian_count exists | PASS | columns include pedestrian_count |
| dataset | safe feature pedestrian_lag_safe_7d exists | PASS | pedestrian_lag_safe_7d in columns |
| dataset | safe feature pedestrian_lag_safe_14d exists | PASS | pedestrian_lag_safe_14d in columns |
| dataset | safe feature pedestrian_rolling_safe_7d exists | PASS | pedestrian_rolling_safe_7d in columns |
| dataset | safe feature pedestrian_rolling_safe_28d exists | PASS | pedestrian_rolling_safe_28d in columns |
| dataset | unsafe old lag columns absent | PASS | present=none |
| dataset | metadata appears before target/features | PASS | first 12 columns=['counter_id', 'counter_name', 'latitude', 'longitude', 'dt', 'hour_bucket', 'source_name', 'publication_delay_days', 'pedestrian_count', 'pedestrian_lag_safe_7d', 'pedestrian_lag_safe_14d', 'pedestrian_rolling_safe_7d'] |
| dataset | date range | PASS | 2014-11-06 to 2026-05-17 |
| dataset | counters included | PASS | 100017942, Y2H19037896, YTH18065596 |
| dataset | missing value summary top 15 | PASS | {'latitude': 9161, 'longitude': 9161, 'counter_name': 9161, 'pedestrian_lag_safe_14d': 685, 'pedestrian_lag_safe_7d': 458, 'pedestrian_rolling_safe_7d': 45, 'pedestrian_rolling_safe_28d': 32, 'day_of_week': 0, 'latest_complete_live_api_date': 0, 'latest_live_api_date': 0, 'live_complete_day_delay_days': 0, 'live_estimated_publication_delay_days': 0, 'publication_delay_source': 0, 'hour_bucket_order': 0, 'is_weekend': 0} |

## Prediction Validation

| section | check | status | details |
| --- | --- | --- | --- |
| predictions | row count is 16,544 | PASS | rows=16,544 |
| predictions | counter_id exists | PASS | counter_id in columns |
| predictions | dt exists | PASS | dt in columns |
| predictions | hour_bucket exists | PASS | hour_bucket in columns |
| predictions | actual column detected | PASS | actual_column=actual |
| predictions | prediction column detected | PASS | prediction_column=prediction |
| predictions | absolute_error exists or can be recomputed | PASS | absolute_error check |
| predictions | percentage_error exists or can be recomputed | PASS | percentage_error check |
| predictions | recomputed MAE/RMSE | PASS | MAE=56.93, RMSE=93.45 |
| predictions | prediction date range | PASS | 2024-01-24 to 2026-05-17 |

## Metrics Validation

| section | check | status | details |
| --- | --- | --- | --- |
| metrics | row count is 41 | PASS | rows=41 |
| metrics | MAE exists | PASS | MAE in columns |
| metrics | RMSE exists | PASS | RMSE in columns |
| metrics | WAPE exists | PASS | WAPE in columns |
| metrics | MAPE exists | PASS | MAPE in columns |
| metrics | Bias exists | PASS | Bias in columns |
| metrics | best model by lowest MAE | PASS | random_forest from baseline_and_holdout with MAE=32.49 |
| metrics | top 10 metrics by MAE | PASS |  metric_priority        metric_source                model               evaluation_window  fold  rows   MAE  RMSE   WAPE    MAPE    Bias train_start  train_end validation_start validation_end  train_rows  validation_rows  selected_feature_count  redundant_feature_count                9 baseline_and_holdout        random_forest validation_walk_forward_split_1   NaN  1022 32.49 50.36 0.1493 20.9757 -0.0065         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN                9 baseline_and_holdout              xgboost validation_walk_forward_split_1   NaN  1022 34.34 51.17 0.1578 24.7508 -0.0003         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN                3      walk_forward_cv        random_forest                             NaN   1.0  1022 35.54 53.28 0.1633 23.3439 -0.0018  2014-11-06 2023-01-23       2023-01-24     2023-04-06     30177.0           1022.0                     9.0                      2.0                3      walk_forward_cv              xgboost                             NaN   1.0  1022 35.76 53.19 0.1643 25.9014  0.0021  2014-11-06 2023-01-23       2023-01-24     2023-04-06     30177.0           1022.0                     9.0                      2.0                1 baseline_and_holdout        random_forest              evaluation_holdout   NaN  8272 36.86 63.51 0.1793 28.5251 -0.0034         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN                1 baseline_and_holdout              xgboost              evaluation_holdout   NaN  8272 39.23 65.73 0.1908 32.3544 -0.0036         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN                9 baseline_and_holdout        random_forest validation_walk_forward_split_5   NaN  1022 40.01 65.05 0.1762 32.4977 -0.0112         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN                9 baseline_and_holdout lag_safe_7d_baseline validation_walk_forward_split_1   NaN  1022 40.62 62.84 0.1867 25.5701 -0.0177         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN                3      walk_forward_cv lag_safe_7d_baseline                             NaN   1.0  1022 40.62 62.84 0.1867 25.5701 -0.0177  2014-11-06 2023-01-23       2023-01-24     2023-04-06     30177.0           1022.0                     9.0                      2.0                9 baseline_and_holdout              xgboost validation_walk_forward_split_5   NaN  1022 41.85 66.67 0.1843 33.2417 -0.0307         NaN        NaN              NaN            NaN         NaN              NaN                     NaN                      NaN |

## Selected Features Validation

| section | check | status | details |
| --- | --- | --- | --- |
| selected_features | row count is 11 | PASS | rows=11 |
| selected_features | feature_name exists | PASS | feature_name in columns |
| selected_features | selected column available | PASS | selected in columns |
| selected_features | coefficient column available | PASS | coefficient in columns |
| selected_features | no empty feature names | PASS | empty_feature_names=0 |
| selected_features | selected feature list | PASS | pedestrian_rolling_safe_7d, pedestrian_rolling_safe_28d, pedestrian_lag_safe_14d, pedestrian_lag_safe_7d, is_weekend, year, month, hour_bucket_order, latitude, day_of_week, longitude |

## Data Dictionary Validation

| section | check | status | details |
| --- | --- | --- | --- |
| data_dictionary | column_name exists | PASS | column_name in columns |
| data_dictionary | inferred_type exists | PASS | inferred_type in columns |
| data_dictionary | missing_count exists | PASS | missing_count in columns |
| data_dictionary | missing_percentage exists | PASS | missing_percentage in columns |
| data_dictionary | example_value exists | PASS | example_value in columns |
| data_dictionary | feature_group exists | PASS | feature_group in columns |
| data_dictionary | all dataset columns appear in dictionary | PASS | missing=none |
| data_dictionary | feature group counts | PASS |   feature_group  count        metadata     12        calendar      4   model_feature      3     lag_feature      2 rolling_feature      2          target      1 |

## README Validation

| section | check | status | details |
| --- | --- | --- | --- |
| readme | README is not empty | PASS | length=2667 |
| readme | mentions point-in-time | PASS | phrase=point-in-time |
| readme | mentions vintage | PASS | phrase=vintage |
| readme | mentions pedestrian_count | PASS | phrase=pedestrian_count |
| readme | mentions forecast horizon | PASS | phrase=forecast horizon |
| readme | mentions publication delay | PASS | phrase=publication delay |
| readme | mentions best model | PASS | phrase=best model |
| readme | mentions limitations | PASS | phrase=limitations |
| readme | mentions next steps | PASS | phrase=next steps |

## Recommended File To Share First

`shareable_outputs/README_FINAL_OUTPUTS.md`

## Warnings

_No rows._

## Recommendation

Ready to share.
