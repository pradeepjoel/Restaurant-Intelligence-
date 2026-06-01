# Rennes live API freshness report

- API status: success
- Dataset: `eco-counter-data`
- Metadata endpoint: `https://rennes-metropole.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco-counter-data`
- Records endpoint: `https://rennes-metropole.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco-counter-data/records`
- Metadata records count: 153058
- Metadata modified: 2026-05-20T11:12:09+00:00
- Metadata data_processed: 2026-05-20T11:12:09+00:00
- Today used by script: 2026-05-20
- Latest live API timestamp: 2026-05-20T06:00:00+02:00
- Latest live API date: 2026-05-20
- Latest complete live API date: 2026-05-19
- Latest local CSV date: 2026-05-17
- Estimated publication delay days from live latest date: 0
- Estimated complete-day delay days: 1

## Why live API freshness matters

The local CSV snapshot can be stale even when the source API has newer records. A point-in-time forecasting table should use features only when the source had already published them at prediction time.

## Availability summary

- Today's data availability: partial
- Yesterday's data availability: complete
- Safe lag recommendation: Live API has at least partial data for today. Do not use current-day actual counts as features. Use lag_1d only after confirming the prior day is complete at extraction time.
- `pedestrian_lag_1d`: pedestrian_lag_1d is conditionally safe for forecasts run after the previous day is complete. It remains unsafe for forecasts made before that freshness check.

## Last 7 days completeness

| date | rows_available | counts_non_null_rows | counts_null_rows | counters_present | counter_ids_present | latest_timestamp_available | is_complete_or_partial | expected_complete_rows_per_day | latest_live_date | latest_local_csv_date | estimated_publication_delay_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-14 | 24 | 24 | 0 | 1 | Y2H19037896 | 2026-05-14T23:00:00+02:00 | complete | 24 | 2026-05-20 | 2026-05-17 | 0 |
| 2026-05-15 | 24 | 24 | 0 | 1 | Y2H19037896 | 2026-05-15T23:00:00+02:00 | complete | 24 | 2026-05-20 | 2026-05-17 | 0 |
| 2026-05-16 | 24 | 24 | 0 | 1 | Y2H19037896 | 2026-05-16T23:00:00+02:00 | complete | 24 | 2026-05-20 | 2026-05-17 | 0 |
| 2026-05-17 | 24 | 24 | 0 | 1 | Y2H19037896 | 2026-05-17T23:00:00+02:00 | complete | 24 | 2026-05-20 | 2026-05-17 | 0 |
| 2026-05-18 | 24 | 24 | 0 | 1 | Y2H19037896 | 2026-05-18T23:00:00+02:00 | complete | 24 | 2026-05-20 | 2026-05-17 | 0 |
| 2026-05-19 | 24 | 24 | 0 | 1 | Y2H19037896 | 2026-05-19T23:00:00+02:00 | complete | 24 | 2026-05-20 | 2026-05-17 | 0 |
| 2026-05-20 | 7 | 7 | 0 | 1 | Y2H19037896 | 2026-05-20T06:00:00+02:00 | partial | 24 | 2026-05-20 | 2026-05-17 | 0 |

## Required column check

| expected_column | api_field | present_in_metadata | present_in_recent_records |
| --- | --- | --- | --- |
| date | date | True | True |
| isoDate | isodate | True | True |
| counts | counts | True | True |
| status | status | True | True |
| ID | id | True | True |
| name | name | True | True |
| sens | sens | True | True |
| counter | counter | True | True |
| geo | geo | True | True |

## Modeling recommendation

For a daily or day-ahead model, prefer lag features that are proven available at extraction time. The live API currently supports checking whether `lag_1d` is safe, but the model pipeline should still run this freshness check before enabling it. For robust offline training without source vintages, `lag_7d` remains the safest baseline.
