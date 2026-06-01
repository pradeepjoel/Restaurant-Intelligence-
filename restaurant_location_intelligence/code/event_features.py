"""
Build V1 event-distance and event-count features.

Expected local source:
    data_sources/events/events.csv

If the source is missing, this script creates:
    data_sources/events/events_template.csv
and writes an empty restaurant_event_features.csv with the required schema.

Future TODO:
- Integrate OpenAgenda, Que Faire Paris, or other event APIs upstream into the
  normalized local events.csv schema. This script intentionally does not call
  event APIs yet.

Run:
    python event_features.py
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import polars as pl

BASE_DIR = Path(__file__).resolve().parent
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
EVENTS_DIR = BASE_DIR / "data_sources" / "events"
EVENTS_CSV = EVENTS_DIR / "events.csv"
EVENTS_TEMPLATE_CSV = EVENTS_DIR / "events_template.csv"
NORMALIZED_EVENTS_CSV = EVENTS_DIR / "events_daily_normalized.csv"
OUTPUT_CSV = BASE_DIR / "restaurant_event_features.csv"
REPORT_MD = BASE_DIR / "event_features_report.md"

EPSG_WGS84 = 4326
EPSG_FRANCE_LAMBERT93 = 2154
EVENT_RADIUS_M = 1000
NEXT_WINDOW_DAYS = 7

EVENT_SOURCE_COLUMNS = [
    "event_id",
    "event_name",
    "event_start_date",
    "event_end_date",
    "latitude",
    "longitude",
    "city",
    "source_name",
]

NORMALIZED_COLUMNS = [
    "event_id",
    "event_name",
    "dt",
    "event_start_date",
    "event_end_date",
    "latitude",
    "longitude",
    "city",
    "source_name",
]

OUTPUT_COLUMNS = [
    "restaurant_id",
    "dt",
    "event_count_1km",
    "nearest_event_distance_m",
    "event_count_next_7d",
]


def _empty_event_features() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _empty_normalized_events() -> pd.DataFrame:
    return pd.DataFrame(columns=NORMALIZED_COLUMNS)


def _write_template() -> None:
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    if EVENTS_TEMPLATE_CSV.exists():
        return
    template = pd.DataFrame(
        [
            {
                "event_id": "example-event-001",
                "event_name": "Example event",
                "event_start_date": "2026-06-01",
                "event_end_date": "2026-06-02",
                "latitude": 48.8566,
                "longitude": 2.3522,
                "city": "Paris",
                "source_name": "manual_template",
            }
        ],
        columns=EVENT_SOURCE_COLUMNS,
    )
    template.to_csv(EVENTS_TEMPLATE_CSV, index=False)


def load_restaurants_2154() -> gpd.GeoDataFrame:
    if not GEOCODED_RESTAURANTS.exists():
        raise FileNotFoundError(f"{GEOCODED_RESTAURANTS} not found.")

    df = pd.read_csv(GEOCODED_RESTAURANTS)
    required = {"restaurant_id", "restaurant_name", "latitude", "longitude"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{GEOCODED_RESTAURANTS.name} missing columns: {missing}")

    geometry = gpd.points_from_xy(df["longitude"], df["latitude"], crs=EPSG_WGS84)
    return gpd.GeoDataFrame(df, geometry=geometry, crs=EPSG_WGS84).to_crs(
        EPSG_FRANCE_LAMBERT93
    )


def _parse_event_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if len(cleaned) >= 10 and cleaned[4:5] == "-" and cleaned[7:8] == "-":
            try:
                return date.fromisoformat(cleaned[:10])
            except ValueError:
                pass

    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def normalize_events(events: pl.DataFrame) -> pd.DataFrame:
    missing = [column for column in EVENT_SOURCE_COLUMNS if column not in events.columns]
    if missing:
        raise ValueError(f"{EVENTS_CSV.name} missing required columns: {missing}")

    rows: list[dict[str, Any]] = []
    for event in events.to_dicts():
        start_value = event.get("event_start_date")
        if start_value is None:
            continue

        start_date = _parse_event_date(start_value)
        if start_date is None:
            continue

        end_value = event.get("event_end_date")
        end_date = _parse_event_date(end_value) or start_date
        if end_date < start_date:
            end_date = start_date

        lat = event.get("latitude")
        lon = event.get("longitude")
        if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
            continue

        current = start_date
        while current <= end_date:
            rows.append(
                {
                    "event_id": str(event.get("event_id")),
                    "event_name": event.get("event_name"),
                    "dt": current,
                    "event_start_date": start_date,
                    "event_end_date": end_date,
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "city": event.get("city"),
                    "source_name": event.get("source_name"),
                }
            )
            current += timedelta(days=1)

    return pd.DataFrame(rows, columns=NORMALIZED_COLUMNS)


def _events_to_gdf(normalized_events: pd.DataFrame) -> gpd.GeoDataFrame:
    if normalized_events.empty:
        return gpd.GeoDataFrame(normalized_events, geometry=[], crs=EPSG_FRANCE_LAMBERT93)

    geometry = gpd.points_from_xy(
        normalized_events["longitude"],
        normalized_events["latitude"],
        crs=EPSG_WGS84,
    )
    return gpd.GeoDataFrame(normalized_events, geometry=geometry, crs=EPSG_WGS84).to_crs(
        EPSG_FRANCE_LAMBERT93
    )


def _event_feature_rows(
    restaurants: gpd.GeoDataFrame,
    events_2154: gpd.GeoDataFrame,
) -> pd.DataFrame:
    if events_2154.empty:
        return _empty_event_features()

    event_dates = pd.date_range(events_2154["dt"].min(), events_2154["dt"].max(), freq="D").date
    rows: list[dict[str, Any]] = []

    for _, restaurant in restaurants.iterrows():
        rid = restaurant["restaurant_id"]

        distances = events_2154.geometry.distance(restaurant.geometry)
        nearest_by_date = (
            pd.DataFrame({"dt": events_2154["dt"].values, "distance_m": distances.values})
            .groupby("dt")["distance_m"]
            .min()
            .to_dict()
        )

        local_events = events_2154.loc[distances <= EVENT_RADIUS_M, ["dt", "event_id"]].copy()
        if local_events.empty:
            count_by_date: dict[date, int] = {}
            events_by_date: dict[date, set[str]] = {}
        else:
            local_events = local_events.drop_duplicates(["dt", "event_id"])
            count_by_date = local_events.groupby("dt")["event_id"].nunique().to_dict()
            events_by_date = {
                dt: set(group["event_id"].astype(str))
                for dt, group in local_events.groupby("dt")
            }

        for dt in event_dates:
            nearest = None
            nearest_value = nearest_by_date.get(dt)
            if nearest_value is not None:
                nearest = round(float(nearest_value), 2)

            upcoming_events: set[str] = set()
            for offset in range(NEXT_WINDOW_DAYS + 1):
                upcoming_events.update(events_by_date.get(dt + timedelta(days=offset), set()))

            rows.append(
                {
                    "restaurant_id": rid,
                    "dt": dt,
                    "event_count_1km": int(count_by_date.get(dt, 0)),
                    "nearest_event_distance_m": nearest,
                    "event_count_next_7d": len(upcoming_events),
                }
            )

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def _format_table(df: pd.DataFrame, max_rows: int = 10) -> str:
    if df.empty:
        return "_No rows._"
    sample = df.head(max_rows)
    header = "| " + " | ".join(sample.columns) + " |"
    sep = "| " + " | ".join("---" for _ in sample.columns) + " |"
    body = [
        "| " + " | ".join(_markdown_cell(row[column]) for column in sample.columns) + " |"
        for _, row in sample.iterrows()
    ]
    return "\n".join([header, sep, *body])


def _markdown_cell(value: Any) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")


def build_report(
    events_found: bool,
    raw_event_count: int,
    normalized_events: pd.DataFrame,
    features: pd.DataFrame,
    warnings: list[str],
) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if normalized_events.empty:
        date_range = "n/a"
    else:
        date_range = f"{normalized_events['dt'].min()} to {normalized_events['dt'].max()}"

    if normalized_events.empty or "source_name" not in normalized_events.columns:
        source_summary = pd.DataFrame()
    else:
        source_summary = (
            normalized_events.groupby("source_name")
            .size()
            .reset_index(name="event_day_rows")
            .sort_values("event_day_rows", ascending=False)
        )

    if features.empty:
        restaurant_maxima = pd.DataFrame()
    else:
        restaurant_maxima = (
            features.groupby("restaurant_id", as_index=False)
            .agg(
                max_event_count_1km=("event_count_1km", "max"),
                max_event_count_next_7d=("event_count_next_7d", "max"),
            )
            .sort_values("restaurant_id")
        )

    sections = [
        "# Event features report",
        "",
        f"Generated by `event_features.py` at {generated}.",
        "",
        f"**Events file found:** {'yes' if events_found else 'no'}",
        f"**Raw events:** {raw_event_count:,}",
        f"**Normalized event-day rows:** {len(normalized_events):,}",
        f"**Date range:** {date_range}",
        f"**Restaurants processed:** {len(pd.read_csv(GEOCODED_RESTAURANTS)) if GEOCODED_RESTAURANTS.exists() else 0:,}",
        f"**Event feature rows generated:** {len(features):,}",
        "",
        "## Outputs",
        "",
        f"- `{NORMALIZED_EVENTS_CSV.relative_to(BASE_DIR)}`",
        f"- `{OUTPUT_CSV.name}`",
        "",
        "## Required events.csv schema",
        "",
        "| Column | Meaning |",
        "|--------|---------|",
        "| `event_id` | Stable event identifier |",
        "| `event_name` | Human-readable event name |",
        "| `event_start_date` | Start date, e.g. `2026-06-01` |",
        "| `event_end_date` | Optional end date; defaults to start date if blank |",
        "| `latitude` / `longitude` | WGS84 event coordinates |",
        "| `city` | Event city |",
        "| `source_name` | Source label, e.g. `manual`, `openagenda`, `que_faire_paris` |",
        "",
        "## Methodology",
        "",
        "- Event dates are expanded to one row per event per active date.",
        "- Restaurant and event points start in EPSG:4326 and are projected to EPSG:2154.",
        "- `event_count_1km` counts events active on `dt` within 1000m.",
        "- `nearest_event_distance_m` is the nearest active event on `dt`.",
        "- `event_count_next_7d` counts distinct events within 1000m active from `dt` through `dt + 7 days`.",
        "",
        "## Warnings / assumptions",
        "",
    ]
    sections.extend(f"- {warning}" for warning in warnings) if warnings else sections.append("_No warnings._")
    sections.extend(
        [
            "- Open event ingestion is handled by `fetch_open_events.py`; current V1 adapters include IDF OpenAgenda, Paris Que Faire, and national OpenAgenda Lyon when available.",
            "- `event_count_next_7d` counts distinct event IDs, so a multi-day event is counted once in the window.",
            "",
            "## Event-day rows by source",
            "",
            _format_table(source_summary),
            "",
            "## Restaurant event maxima",
            "",
            _format_table(restaurant_maxima),
            "",
            "## Sample normalized event-day rows",
            "",
            _format_table(normalized_events),
            "",
            "## Sample event feature rows",
            "",
            _format_table(features),
            "",
        ]
    )
    return "\n".join(sections)


def run() -> tuple[Path, Path, Path]:
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    restaurants = load_restaurants_2154()
    warnings: list[str] = []

    if not EVENTS_CSV.exists():
        _write_template()
        normalized = _empty_normalized_events()
        features = _empty_event_features()
        normalized.to_csv(NORMALIZED_EVENTS_CSV, index=False)
        features.to_csv(OUTPUT_CSV, index=False)
        warnings.append(
            f"{EVENTS_CSV.relative_to(BASE_DIR)} not found; created template and empty event feature output."
        )
        report = build_report(False, 0, normalized, features, warnings)
        REPORT_MD.write_text(report, encoding="utf-8")
        print(f"Events file found: no")
        print(f"Wrote {EVENTS_TEMPLATE_CSV}")
        print(f"Wrote {NORMALIZED_EVENTS_CSV}")
        print(f"Wrote {OUTPUT_CSV}")
        print(f"Wrote {REPORT_MD}")
        return NORMALIZED_EVENTS_CSV, OUTPUT_CSV, REPORT_MD

    raw_events = pl.read_csv(EVENTS_CSV, try_parse_dates=False)
    normalized = normalize_events(raw_events)
    normalized.to_csv(NORMALIZED_EVENTS_CSV, index=False)
    events_2154 = _events_to_gdf(normalized)
    features = _event_feature_rows(restaurants, events_2154)
    features.to_csv(OUTPUT_CSV, index=False)

    if normalized.empty:
        warnings.append("events.csv was found but no valid event-day rows were produced.")

    report = build_report(True, raw_events.height, normalized, features, warnings)
    REPORT_MD.write_text(report, encoding="utf-8")
    print("Events file found: yes")
    print(f"Raw events: {raw_events.height:,}")
    print(f"Normalized event-day rows: {len(normalized):,}")
    print(f"Event feature rows: {len(features):,}")
    print(f"Wrote {NORMALIZED_EVENTS_CSV}")
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")
    return NORMALIZED_EVENTS_CSV, OUTPUT_CSV, REPORT_MD


if __name__ == "__main__":
    run()
