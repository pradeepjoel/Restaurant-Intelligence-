"""
Per-restaurant source coverage indicators for the Streamlit dashboard.

Evaluates generated feature tables only. Distinguishes France-wide sources from
regional extracts and fallbacks (OSM regions, IDFM GTFS, TCL/SYTRAL stops, events).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# Display labels for the coverage table.
STATUS_COVERED = "✅ Covered"
STATUS_PARTIAL = "⚠️ Partial / source regional"
STATUS_NOT_COVERED = "❌ Not covered by current downloaded source"

SOURCE_LABELS = [
    "SIRENE business features",
    "INSEE population features",
    "Weather features",
    "Public holidays",
    "School vacation zone",
    "BPE features",
    "OSM features",
    "GTFS transport features",
    "Events features",
]

# Sources that depend on regional downloads in the current V1 demo.
REGIONAL_SOURCES = {
    "BPE features",
    "OSM features",
    "GTFS transport features",
    "Events features",
}

BPE_DISTANCE_COLUMNS = [
    "nearest_bpe_education_distance_m",
    "nearest_bpe_health_distance_m",
    "nearest_bpe_transport_distance_m",
    "nearest_bpe_sports_leisure_culture_distance_m",
    "nearest_bpe_tourism_distance_m",
    "nearest_bpe_commerce_services_distance_m",
]


def _static_row(static_df: pd.DataFrame, restaurant_id: str) -> pd.Series:
    if static_df.empty or "restaurant_id" not in static_df.columns:
        return pd.Series(dtype="object")
    match = static_df[static_df["restaurant_id"].astype(str) == str(restaurant_id)]
    if match.empty:
        return pd.Series(dtype="object")
    return match.iloc[0]


def _daily_subset(daily_df: pd.DataFrame, restaurant_id: str) -> pd.DataFrame:
    if daily_df.empty or "restaurant_id" not in daily_df.columns:
        return pd.DataFrame()
    return daily_df[daily_df["restaurant_id"].astype(str) == str(restaurant_id)].copy()


def _columns_present(frame: pd.DataFrame, columns: list[str]) -> bool:
    return bool(columns) and any(col in frame.columns for col in columns)


def _sirene_covered(static_row: pd.Series) -> bool:
    for col in ("competitor_restaurant_count_500m", "active_establishment_count_500m"):
        if col in static_row.index and pd.notna(static_row[col]):
            return True
    return False


def _insee_covered(static_row: pd.Series) -> bool:
    return "population_500m" in static_row.index and pd.notna(static_row["population_500m"])


def _weather_covered(daily: pd.DataFrame) -> bool:
    if not _columns_present(daily, ["weather_temperature_mean"]):
        return False
    return bool(daily["weather_temperature_mean"].notna().any())


def _holiday_covered(daily: pd.DataFrame) -> bool:
    return _columns_present(daily, ["holiday_flag"])


def _school_vacation_covered(daily: pd.DataFrame) -> bool:
    if not _columns_present(daily, ["school_zone", "school_vacation_flag"]):
        return False
    return bool(daily["school_zone"].notna().any())


def _bpe_covered(static_row: pd.Series) -> bool:
    if "bpe_total_count_1000m" in static_row.index:
        value = static_row["bpe_total_count_1000m"]
        if pd.notna(value) and float(value) > 0:
            return True
    for col in BPE_DISTANCE_COLUMNS:
        if col in static_row.index and pd.notna(static_row[col]):
            return True
    return False


def _osm_covered(static_row: pd.Series) -> bool:
    if "osm_poi_count_500m" in static_row.index:
        value = static_row["osm_poi_count_500m"]
        if pd.notna(value) and float(value) > 0:
            return True
    if "nearest_osm_food_m" in static_row.index and pd.notna(static_row["nearest_osm_food_m"]):
        return True
    return False


def _gtfs_covered(static_row: pd.Series) -> bool:
    if "gtfs_stop_count_1000m" in static_row.index:
        value = static_row["gtfs_stop_count_1000m"]
        if pd.notna(value) and float(value) > 0:
            return True
    if "nearest_gtfs_stop_m" in static_row.index and pd.notna(static_row["nearest_gtfs_stop_m"]):
        return True
    return False


def _events_covered(daily: pd.DataFrame) -> bool:
    if _columns_present(daily, ["event_count_next_7d"]):
        if (daily["event_count_next_7d"].fillna(0) > 0).any():
            return True
    if _columns_present(daily, ["event_count_1km"]):
        if (daily["event_count_1km"].fillna(0) > 0).any():
            return True
    return False


def _status_label(covered: bool, columns_present: bool, is_regional: bool) -> str:
    if covered:
        return STATUS_COVERED
    if is_regional and columns_present:
        return STATUS_PARTIAL
    if not columns_present:
        return STATUS_NOT_COVERED
    return STATUS_NOT_COVERED


def _evaluate_source(
    source_label: str,
    covered: bool,
    columns_present: bool,
) -> str:
    return _status_label(covered, columns_present, source_label in REGIONAL_SOURCES)


def build_restaurant_coverage_table(
    restaurant_ids: list[str],
    restaurant_names: dict[str, str],
    static_df: pd.DataFrame,
    daily_df: pd.DataFrame,
) -> pd.DataFrame:
    """One row per restaurant; one column per source with status labels."""
    rows: list[dict[str, Any]] = []

    static_cols = set(static_df.columns) if not static_df.empty else set()
    daily_cols = set(daily_df.columns) if not daily_df.empty else set()

    for rid in restaurant_ids:
        name = restaurant_names.get(rid, rid)
        static_row = _static_row(static_df, rid)
        daily = _daily_subset(daily_df, rid)

        checks = [
            (
                "SIRENE business features",
                _sirene_covered(static_row),
                bool(
                    {"competitor_restaurant_count_500m", "active_establishment_count_500m"}
                    & static_cols
                ),
            ),
            (
                "INSEE population features",
                _insee_covered(static_row),
                "population_500m" in static_cols,
            ),
            (
                "Weather features",
                _weather_covered(daily),
                "weather_temperature_mean" in daily_cols,
            ),
            (
                "Public holidays",
                _holiday_covered(daily),
                "holiday_flag" in daily_cols,
            ),
            (
                "School vacation zone",
                _school_vacation_covered(daily),
                bool({"school_zone", "school_vacation_flag"} & daily_cols),
            ),
            (
                "BPE features",
                _bpe_covered(static_row),
                bool({"bpe_total_count_1000m", *BPE_DISTANCE_COLUMNS} & static_cols),
            ),
            (
                "OSM features",
                _osm_covered(static_row),
                bool({"osm_poi_count_500m", "nearest_osm_food_m"} & static_cols),
            ),
            (
                "GTFS transport features",
                _gtfs_covered(static_row),
                bool({"gtfs_stop_count_1000m", "nearest_gtfs_stop_m"} & static_cols),
            ),
            (
                "Events features",
                _events_covered(daily),
                bool({"event_count_next_7d", "event_count_1km"} & daily_cols),
            ),
        ]

        row: dict[str, Any] = {"Restaurant": f"{rid} · {name}"}
        for label, covered, columns_present in checks:
            row[label] = _evaluate_source(label, covered, columns_present)
        rows.append(row)

    return pd.DataFrame(rows)


def restaurant_needs_regional_sources(coverage_table: pd.DataFrame) -> list[str]:
    """Restaurant labels that lack full regional source coverage (for Lyon-style callout)."""
    if coverage_table.empty:
        return []

    needs: list[str] = []
    for _, row in coverage_table.iterrows():
        regional_statuses = [row[label] for label in REGIONAL_SOURCES if label in row.index]
        if any(status != STATUS_COVERED for status in regional_statuses):
            needs.append(str(row["Restaurant"]))
    return needs


LYON_EXPANSION_ITEMS = [
    "Keep **Auvergne-Rhône-Alpes** OSM extract refreshed for Lyon POIs.",
    "Use **Lyon / SYTRAL / TCL** GTFS when accessible; current V1 uses stop-point JSON fallback.",
    "Keep the **national OpenAgenda Lyon** event adapter refreshed; add city/regional sources for deeper event coverage.",
    "Confirm **full France BPE** coverage or add the correct regional BPE extract for Lyon.",
]

LYON_TRANSPORT_NOTE = (
    "Lyon transport uses TCL/SYTRAL stop-point JSON fallback because the direct "
    "GTFS download was protected."
)

COVERAGE_EXPLANATION = (
    "The pipeline architecture is reusable across France, but some current source files "
    "are regional. Lyon now has local OSM and transport coverage when the Rhone-Alpes "
    "OSM extract and TCL/SYTRAL stop JSON are present. Lyon event coverage is available "
    "when the national OpenAgenda Lyon adapter has fetched usable records, though event "
    "history remains source-dependent."
)
