# Open events fetch report

Fetch window: 2021-01-01 to 2026-05-26

## Sources queried

- Ile-de-France OpenAgenda
  Endpoints attempted:
  - `https://data.iledefrance.fr/api/explore/v2.1/catalog/datasets/evenements-publics-cibul/records`
  Raw events fetched/loaded: 112,602
  Normalized rows: 358,896
  Skipped for missing dates: 0
  Skipped for missing coordinates: 1
- Que Faire a Paris
  Endpoints attempted:
  - `https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/que-faire-a-paris-/records`
  Raw events fetched/loaded: 1,389
  Normalized rows: 15,413
  Skipped for missing dates: 0
  Skipped for missing coordinates: 25
- National OpenAgenda Lyon/Rhone
  Endpoints attempted:
  - `https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/evenements-publics-openagenda/records`
  Raw events fetched/loaded: 11,780
  Normalized rows: 26,177
  Skipped for missing dates: 0
  Skipped for missing coordinates: 1
  Lyon bbox records: 8,966

## Outputs

- `data_sources/events/events.csv`
- `data_sources/events/raw_idf_events_sample.json`
- `data_sources/events/raw_paris_events_sample.json`
- `data_sources/events/raw_national_openagenda_lyon_sample.json`
- `data_sources/events/lyon_openagenda_events_cache.csv`
- `restaurant_event_features.csv`
- `restaurant_daily_context_features_with_events.csv`

Normalized events written: 399,845
Event date range: 2021-01-01 to 2026-05-26

## Downstream command output

```text
$ python event_features.py
Events file found: yes
Raw events: 399,845
Normalized event-day rows: 516,846
Event feature rows: 3,944
Wrote /Users/pattern115/Desktop/resturant-location-intelligence/data_sources/events/events_daily_normalized.csv
Wrote /Users/pattern115/Desktop/resturant-location-intelligence/restaurant_event_features.csv
Wrote /Users/pattern115/Desktop/resturant-location-intelligence/event_features_report.md
$ python join_events_to_daily_context.py
Daily rows: 3,930
Event feature rows: 3,944
Output rows: 3,930
Wrote /Users/pattern115/Desktop/resturant-location-intelligence/restaurant_daily_context_features_with_events.csv
```

## Sample normalized rows

| event_id | event_name | event_start_date | event_end_date | latitude | longitude | city | source_name |
| --- | --- | --- | --- | --- | --- | --- | --- |
| idf_261764 | ma p'tite folie | 2021-01-01 | 2021-01-01 | 48.827068 | 2.313375 | Paris | idf_openagenda |
| idf_53906120 | Histoires d'un soir | 2021-01-01 | 2021-01-01 | 48.724561 | 2.148065 | Saclay | idf_openagenda |
| idf_55766570 | Info pratique \| Pharmacie de garde vendredi 1er janvier | 2021-01-01 | 2021-01-01 | 48.831068 | 2.278934 | Issy-les-Moulineaux | idf_openagenda |
| idf_60172032 | Par les Passés-pièce sonore en ligne | 2021-01-01 | 2021-01-01 | 48.7876 | 2.39164 | Vitry-sur-Seine | idf_openagenda |
| idf_76528199 | Assistez en ligne au concert du Nouvel an du Musée | 2021-01-01 | 2021-01-01 | 48.822678 | 2.273414 | Issy-les-Moulineaux | idf_openagenda |
| idf_8876727 | FORMATION LINGUISTIQUE A VISEE PROFESSIONELLE | 2021-01-01 | 2021-01-01 | 48.88574 | 2.410784 | Pantin | idf_openagenda |
| idf_26256516 | Ciné-Zombies : Dernier train pour Busan | 2021-01-02 | 2021-01-02 | 48.883948 | 2.440764 | Romainville | idf_openagenda |
| idf_60172032 | Par les Passés-pièce sonore en ligne | 2021-01-02 | 2021-01-02 | 48.7876 | 2.39164 | Vitry-sur-Seine | idf_openagenda |
| idf_62503600 | Ciné-Zombies : Peninsula | 2021-01-02 | 2021-01-02 | 48.883948 | 2.440764 | Romainville | idf_openagenda |
| idf_16173343 | Oratorio “Sainte Geneviève” | 2021-01-03 | 2021-01-03 | 48.877801 | 2.341874 | Paris | idf_openagenda |

## Sample Lyon events

| event_id | event_name | event_start_date | event_end_date | latitude | longitude | city | source_name |
| --- | --- | --- | --- | --- | --- | --- | --- |
| national_oa_lyon_35130025 | Digital League - Kick-Off : le premier rdv networking de l'année ! | 2021-01-11 | 2021-01-11 | 45.761812 | 4.849317 | Lyon | national_openagenda_lyon |
| national_oa_lyon_40433106 | Formation : Comment en faire un levier pour agir sur la reprise 2021 ? | 2021-01-12 | 2021-01-12 | 45.765171 | 4.861884 | Lyon | national_openagenda_lyon |
| national_oa_lyon_2592631 | IRIIG - JeDII : la bourse comme levier de croissance : motivation, modalités de mise en œuvre et premiers retours d'Obiz© | 2021-01-13 | 2021-01-13 | 45.737182 | 4.81982 | Lyon | national_openagenda_lyon |
| national_oa_lyon_71959401 | Grand quiz spécial BD | 2021-01-21 | 2021-01-21 | 45.697661 | 4.794847 | Saint-Genis-Laval | national_openagenda_lyon |
| national_oa_lyon_38195229 | Battle d'illustrateurs BD | 2021-01-22 | 2021-01-22 | 45.757279 | 4.724791 | Saint-Genis-les-Ollières | national_openagenda_lyon |
| national_oa_lyon_71959401 | Grand quiz spécial BD | 2021-01-22 | 2021-01-22 | 45.697661 | 4.794847 | Saint-Genis-Laval | national_openagenda_lyon |
| national_oa_lyon_98508286 | Rencontre d'auteur | 2021-01-22 | 2021-01-22 | 45.694208 | 4.93645 | Saint-Priest | national_openagenda_lyon |
| national_oa_lyon_3519202 | Rencontre avec Chloé Cruchaudet, scénariste, auteure, dessinatrice de BD | 2021-01-23 | 2021-01-23 | 45.697661 | 4.794847 | Saint-Genis-Laval | national_openagenda_lyon |
| national_oa_lyon_39047036 | Battle de BD en direct | 2021-01-23 | 2021-01-23 | 45.697661 | 4.794847 | Saint-Genis-Laval | national_openagenda_lyon |
| national_oa_lyon_48282964 | Zerriouh, mangaka lyonnais | 2021-01-23 | 2021-01-23 | 45.834262 | 4.77054 | Limonest | national_openagenda_lyon |

## Warnings / assumptions

- Open event history can be incomplete or uneven by source. Treat these V1 event features as useful demand signals, not a complete historical event ledger.
- Current event ingestion includes Ile-de-France OpenAgenda, Que Faire a Paris, and national OpenAgenda records filtered to the Lyon bbox when available.
- Different open-data sources can describe the same event, so cross-source duplicates may remain.
- DataGrandLyon / Ville de Lyon event portals should be revisited later; the mayor agenda is intentionally not used as demand-driving public event data.
- Ile-de-France OpenAgenda was loaded from local cache.
- Que Faire a Paris was loaded from local cache.
