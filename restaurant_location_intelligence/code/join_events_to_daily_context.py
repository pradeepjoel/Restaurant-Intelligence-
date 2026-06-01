"""
Join V1 event features onto the location-aware daily context table.

Run:
    python join_events_to_daily_context.py
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

BASE_DIR = Path(__file__).resolve().parent
DAILY_CONTEXT_CSV = BASE_DIR / "restaurant_daily_context_features_location_aware.csv"
EVENT_FEATURES_CSV = BASE_DIR / "restaurant_event_features.csv"
OUTPUT_CSV = BASE_DIR / "restaurant_daily_context_features_with_events.csv"

EVENT_COLUMNS = [
    "restaurant_id",
    "dt",
    "event_count_1km",
    "nearest_event_distance_m",
    "event_count_next_7d",
]


def _empty_event_features() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "restaurant_id": pl.String,
            "dt": pl.Date,
            "event_count_1km": pl.Int64,
            "nearest_event_distance_m": pl.Float64,
            "event_count_next_7d": pl.Int64,
        }
    )


def load_event_features() -> pl.DataFrame:
    if not EVENT_FEATURES_CSV.exists():
        print(f"Event features missing: {EVENT_FEATURES_CSV.name}; using empty event table.")
        return _empty_event_features()

    events = pl.read_csv(EVENT_FEATURES_CSV, try_parse_dates=True)
    if events.is_empty():
        return _empty_event_features()

    missing = [column for column in EVENT_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError(f"{EVENT_FEATURES_CSV.name} missing columns: {missing}")

    return events.select(EVENT_COLUMNS).with_columns(pl.col("dt").cast(pl.Date))


def run() -> Path:
    if not DAILY_CONTEXT_CSV.exists():
        raise FileNotFoundError(f"{DAILY_CONTEXT_CSV} not found.")

    daily = pl.read_csv(DAILY_CONTEXT_CSV, try_parse_dates=True).with_columns(
        pl.col("dt").cast(pl.Date)
    )
    events = load_event_features()

    joined = (
        daily.join(events, on=["restaurant_id", "dt"], how="left")
        .with_columns(
            pl.col("event_count_1km").fill_null(0).cast(pl.Int64),
            pl.col("event_count_next_7d").fill_null(0).cast(pl.Int64),
        )
    )

    duplicate_count = joined.group_by(["restaurant_id", "dt"]).len().filter(pl.col("len") > 1).height
    if duplicate_count:
        raise ValueError(f"Found {duplicate_count:,} duplicate restaurant_id + dt rows after event join.")

    joined.write_csv(OUTPUT_CSV)
    print(f"Daily rows: {daily.height:,}")
    print(f"Event feature rows: {events.height:,}")
    print(f"Output rows: {joined.height:,}")
    print(f"Wrote {OUTPUT_CSV}")
    return OUTPUT_CSV


if __name__ == "__main__":
    run()
