# Pedestrian target table report

- Source file: `/Users/pattern115/Desktop/resturant-location-intelligence/rennes_ecocounter.csv`
- Path note: Using fallback source path: rennes_ecocounter.csv. The requested data_sources/rennes_ecocounter.csv file is not present.
- Raw rows: 152,986
- Output rows: 149,216
- Excluded rows with missing target or timestamp: 3,770
- Missing target rows in source: 3,770
- Output rows with missing geo: 31,399
- Counters in output: 3
- Date range: 2014-11-06 to 2026-05-17
- Estimated publication delay days: 3

Missing pedestrian counts are not filled blindly. Rows without a usable target are excluded from the model target table.

## Sample rows

| counter_id | counter_name | dt | datetime | hour | hour_bucket | pedestrian_count | latitude | longitude | source_name | available_at | publication_delay_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100017942 |  | 2014-11-06 | 2014-11-06 14:00:00 | 14 | lunch | 24.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 15:00:00 | 15 | afternoon | 22.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 16:00:00 | 16 | afternoon | 19.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 17:00:00 | 17 | afternoon | 50.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 18:00:00 | 18 | evening | 47.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 19:00:00 | 19 | evening | 30.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 20:00:00 | 20 | evening | 21.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 21:00:00 | 21 | night | 7.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 22:00:00 | 22 | night | 4.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
| 100017942 |  | 2014-11-06 | 2014-11-06 23:00:00 | 23 | night | 4.0 |  |  | rennes_ecocounter_local_csv | 2014-11-09 | 3 |
