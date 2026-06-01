# Source freshness last-7-days audit

- Source file: `/Users/pattern115/Desktop/resturant-location-intelligence/rennes_ecocounter.csv`
- Path note: Using fallback source path: rennes_ecocounter.csv. The requested data_sources/rennes_ecocounter.csv file is not present.
- Freshness is based on local CSV snapshot, not live API.
- Today used by script: 2026-05-20
- Latest available date with non-null counts: 2026-05-17
- Estimated publication delay days: 3
- Combined local/live freshness output: `source_freshness_last7_combined.csv`

## Last 7 days

| dt | rows | non_null_count_rows | missing_count_rows | counters_present | data_exists | freshness_basis | latest_available_date | estimated_publication_delay_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-14 | 24 | 24 | 0 | 1 | True | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |
| 2026-05-15 | 24 | 24 | 0 | 1 | True | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |
| 2026-05-16 | 24 | 24 | 0 | 1 | True | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |
| 2026-05-17 | 7 | 7 | 0 | 1 | True | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |
| 2026-05-18 | 0 | 0 | 0 | 0 | False | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |
| 2026-05-19 | 0 | 0 | 0 | 0 | False | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |
| 2026-05-20 | 0 | 0 | 0 | 0 | False | local_csv_snapshot_not_live_api | 2026-05-17 | 3 |

## Interpretation

If the latest available date is behind today, features based on actual counts must respect that publication delay. For example, with a 3-day delay, yesterday's pedestrian count is not point-in-time safe for a same-day forecast.
