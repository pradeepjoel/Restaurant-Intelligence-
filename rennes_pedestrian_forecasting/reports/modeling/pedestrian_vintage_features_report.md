# Pedestrian vintage feature report

- Input rows: 149,216
- Output rows: 43,559
- Date range: 2014-11-06 to 2026-05-17
- Counters: 3
- Hour buckets: 7
- Publication delay used for safe features: 1 day(s)
- Delay source: rennes_live_api_freshness_last7.csv
- Raw live API latest-date delay: 0
- Live API complete-day delay: 1
- Latest live API date: 2026-05-20
- Latest complete live API date: 2026-05-19
- Warning: None

Lag and rolling features use only values whose source date would be available before the prediction date. The old `pedestrian_lag_1d`, `pedestrian_lag_7d`, `pedestrian_rolling_7d`, and `pedestrian_rolling_28d` columns were removed and replaced with explicitly safe feature names.

Unsafe short lags removed: `pedestrian_lag_1d`, `pedestrian_lag_2d`, `pedestrian_lag_3d`.
Safe features created: `pedestrian_lag_safe_7d`, `pedestrian_lag_safe_14d`, `pedestrian_rolling_safe_7d`, `pedestrian_rolling_safe_28d`.

## Feature null counts

| feature | null_count |
| --- | --- |
| pedestrian_lag_safe_7d | 458 |
| pedestrian_lag_safe_14d | 685 |
| pedestrian_rolling_safe_7d | 45 |
| pedestrian_rolling_safe_28d | 32 |

## Sample rows

| counter_id | dt | hour_bucket | counter_name | pedestrian_count | latitude | longitude | source_name | publication_delay_days | hour_bucket_order | year | month | day_of_week | is_weekend | publication_delay_source | live_estimated_publication_delay_days | live_complete_day_delay_days | latest_live_api_date | latest_complete_live_api_date | latest_source_date_available_for_features | pedestrian_lag_safe_7d | pedestrian_lag_safe_14d | pedestrian_rolling_safe_7d | pedestrian_rolling_safe_28d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100017942 | 2014-11-06 | lunch |  | 24.0 |  |  | rennes_ecocounter_local_csv | 1 | 3 | 2014 | 11 | 4 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-05 |  |  |  |  |
| 100017942 | 2014-11-06 | afternoon |  | 91.0 |  |  | rennes_ecocounter_local_csv | 1 | 4 | 2014 | 11 | 4 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-05 |  |  |  |  |
| 100017942 | 2014-11-06 | evening |  | 98.0 |  |  | rennes_ecocounter_local_csv | 1 | 5 | 2014 | 11 | 4 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-05 |  |  |  |  |
| 100017942 | 2014-11-06 | night |  | 15.0 |  |  | rennes_ecocounter_local_csv | 1 | 6 | 2014 | 11 | 4 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-05 |  |  |  |  |
| 100017942 | 2014-11-07 | overnight |  | 14.0 |  |  | rennes_ecocounter_local_csv | 1 | 0 | 2014 | 11 | 5 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-06 |  |  |  |  |
| 100017942 | 2014-11-07 | early_morning |  | 28.0 |  |  | rennes_ecocounter_local_csv | 1 | 1 | 2014 | 11 | 5 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-06 |  |  |  |  |
| 100017942 | 2014-11-07 | morning |  | 32.0 |  |  | rennes_ecocounter_local_csv | 1 | 2 | 2014 | 11 | 5 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-06 |  |  |  |  |
| 100017942 | 2014-11-07 | lunch |  | 61.0 |  |  | rennes_ecocounter_local_csv | 1 | 3 | 2014 | 11 | 5 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-06 |  |  | 24.0 | 24.0 |
| 100017942 | 2014-11-07 | afternoon |  | 76.0 |  |  | rennes_ecocounter_local_csv | 1 | 4 | 2014 | 11 | 5 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-06 |  |  | 91.0 | 91.0 |
| 100017942 | 2014-11-07 | evening |  | 69.0 |  |  | rennes_ecocounter_local_csv | 1 | 5 | 2014 | 11 | 5 | False | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2014-11-06 |  |  | 98.0 | 98.0 |
