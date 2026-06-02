# Restaurant Location Intelligence + Rennes Pedestrian Forecasting

This repository is a cleaned delivery package for two related analytics tracks:

1. **Restaurant location intelligence**: enriches restaurant addresses with static spatial context such as population, establishments, BPE facilities, OSM POIs, GTFS transport access, weather/calendar signals, and nearby events.
2. **Rennes pedestrian forecasting**: builds a point-in-time safe forecasting dataset from Eco-counter pedestrian counts and evaluates baseline and learned models.

The most polished CEO/client-facing outputs are in:

`rennes_pedestrian_forecasting/outputs/shareable_outputs/`

Open this file first:

`rennes_pedestrian_forecasting/outputs/shareable_outputs/README_FINAL_OUTPUTS.md`

## Executive Dashboard

To open a dashboard view of the project:

```bash
pip install -r requirements.txt
streamlit run executive_dashboard.py
```

The dashboard explains:

- what was built,
- point-in-time / vintage methodology,
- model scores,
- actual vs predicted examples,
- selected features,
- restaurant geospatial context,
- which files to share first.

## Key Results

- Final readable modeling dataset: 43,559 rows and 24 columns.
- Final readable prediction file: 16,544 rows.
- Final readable metrics file: 41 rows, sorted by evaluation importance.
- Best learned holdout model: Random Forest.
- Validation status: 64 PASS, 0 WARNING, 0 FAIL.

## Why This Is Point-In-Time Safe

For forecasting, a feature can only be used if it was available at prediction time. The Rennes pipeline checks live API freshness, estimates publication delay, removes unsafe lag features, and keeps safe lag/rolling features such as:

- `pedestrian_lag_safe_7d`
- `pedestrian_lag_safe_14d`
- `pedestrian_rolling_safe_7d`
- `pedestrian_rolling_safe_28d`

## Folder Guide

- `rennes_pedestrian_forecasting/outputs/shareable_outputs/`: clean files to share first.
- `rennes_pedestrian_forecasting/code/`: code reference for the Rennes forecasting pipeline.
- `rennes_pedestrian_forecasting/reports/`: methodology, validation, freshness, modeling, and error-analysis reports.
- `restaurant_location_intelligence/`: restaurant geospatial feature engineering outputs and code reference.
- `data_sources/README_DATA.md`: external data sources needed to rerun the full pipeline.
- `manifest.csv`: all copied files with original paths and sizes.

## Notes For GitHub

Raw data, virtual environments, caches, parquet files, shapefiles, and large local downloads are intentionally excluded. This keeps the repository readable and small enough to review.
