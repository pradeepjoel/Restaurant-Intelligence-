# Shareable Outputs Validation Report

## Row And Column Preservation

- Input vintage rows: 43,559
- Output readable rows: 43,559
- Input vintage columns: 24
- Output readable columns: 24
- No rows dropped: True
- No columns dropped: True

## Dataset Checks

- Date range: 2014-11-06 to 2026-05-17
- Counters included: 100017942, Y2H19037896, YTH18065596
- Duplicate `counter_id + dt + hour_bucket` rows: 0

## Output Counts

- Prediction rows: 16,544
- Metric rows: 41
- Selected feature rows: 11

## First 20 Columns

counter_id, counter_name, latitude, longitude, dt, hour_bucket, source_name, publication_delay_days, pedestrian_count, pedestrian_lag_safe_7d, pedestrian_lag_safe_14d, pedestrian_rolling_safe_7d, pedestrian_rolling_safe_28d, year, month, day_of_week, is_weekend, hour_bucket_order, publication_delay_source, live_estimated_publication_delay_days

## Sample 10 Rows

| counter_id | counter_name | latitude | longitude | dt | hour_bucket | source_name | publication_delay_days | pedestrian_count | pedestrian_lag_safe_7d | pedestrian_lag_safe_14d | pedestrian_rolling_safe_7d | pedestrian_rolling_safe_28d | year | month | day_of_week | is_weekend | hour_bucket_order | publication_delay_source | live_estimated_publication_delay_days | live_complete_day_delay_days | latest_live_api_date | latest_complete_live_api_date | latest_source_date_available_for_features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | afternoon | rennes_ecocounter_local_csv | 1 | 0.0 |  |  |  |  | 2018 | 6 | 1 | False | 4 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | early_morning | rennes_ecocounter_local_csv | 1 | 0.0 |  |  |  |  | 2018 | 6 | 1 | False | 1 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | evening | rennes_ecocounter_local_csv | 1 | 60.0 |  |  |  |  | 2018 | 6 | 1 | False | 5 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | lunch | rennes_ecocounter_local_csv | 1 | 0.0 |  |  |  |  | 2018 | 6 | 1 | False | 3 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | morning | rennes_ecocounter_local_csv | 1 | 0.0 |  |  |  |  | 2018 | 6 | 1 | False | 2 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | night | rennes_ecocounter_local_csv | 1 | 50.0 |  |  |  |  | 2018 | 6 | 1 | False | 6 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-18 | overnight | rennes_ecocounter_local_csv | 1 | 0.0 |  |  |  |  | 2018 | 6 | 1 | False | 0 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-17 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-19 | afternoon | rennes_ecocounter_local_csv | 1 | 28.0 |  |  | 0.0 | 0.0 | 2018 | 6 | 2 | False | 4 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-18 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-19 | early_morning | rennes_ecocounter_local_csv | 1 | 0.0 |  |  | 0.0 | 0.0 | 2018 | 6 | 2 | False | 1 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-18 |
| YTH18065596 | Eco-Display Place de Bretagne | 48.11003 | -1.68414 | 2018-06-19 | evening | rennes_ecocounter_local_csv | 1 | 42.0 |  |  | 60.0 | 60.0 | 2018 | 6 | 2 | False | 5 | rennes_live_api_freshness_last7.csv | 0 | 1 | 2026-05-20 | 2026-05-19 | 2018-06-18 |
