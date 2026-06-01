"""
Streamlit dashboard for the restaurant location intelligence demo.

Run:
    streamlit run restaurant_intelligence_dashboard.py

This dashboard reads the feature files produced by the pipeline and presents a
founder-friendly view of static spatial context plus daily dynamic signals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from dashboard_coverage import (
    COVERAGE_EXPLANATION,
    LYON_EXPANSION_ITEMS,
    LYON_TRANSPORT_NOTE,
    build_restaurant_coverage_table,
    restaurant_needs_regional_sources,
)
from dashboard_map_utils import (
    ZOOM_FOCUS,
    build_folium_map,
    folium_to_html,
    load_dashboard_point_exports,
    restaurant_locations_df,
)

BASE_DIR = Path(__file__).resolve().parent

DAILY_CONTEXT_CSV = BASE_DIR / "restaurant_daily_context_features_with_events.csv"
STATIC_FEATURES_CSV = BASE_DIR / "restaurant_complete_location_intelligence_features.csv"
EVENT_FEATURES_CSV = BASE_DIR / "restaurant_event_features.csv"
GTFS_FEATURES_CSV = BASE_DIR / "restaurant_gtfs_features.csv"
OSM_FEATURES_CSV = BASE_DIR / "restaurant_osm_features.csv"
BPE_FEATURES_CSV = BASE_DIR / "restaurant_bpe_features.csv"
OSM_POINTS_CSV = BASE_DIR / "dashboard_osm_points_near_restaurants.csv"
TRANSPORT_POINTS_CSV = BASE_DIR / "dashboard_transport_points_near_restaurants.csv"


st.set_page_config(
    page_title="Restaurant Location Intelligence",
    layout="wide",
)


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    .metric-card {
        border: 1px solid #e6e8eb;
        border-radius: 8px;
        padding: 16px 18px;
        background: #ffffff;
        min-height: 104px;
    }
    .metric-card .label {
        color: #64748b;
        font-size: 0.82rem;
        margin-bottom: 8px;
    }
    .metric-card .value {
        color: #111827;
        font-size: 1.55rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .flow-box {
        border: 1px solid #e6e8eb;
        border-radius: 8px;
        padding: 16px 18px;
        background: #f8fafc;
        font-size: 1.05rem;
        color: #1f2937;
    }
    .small-muted {
        color: #64748b;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV safely; missing files return an empty DataFrame."""
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=parse_dates)


def file_status(path: Path) -> str:
    return "available" if path.exists() else "missing"


def value_or_dash(value: Any, decimals: int = 0) -> str:
    """Format dashboard values without exposing pandas NaN to viewers."""
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, float):
        return f"{value:,.{decimals}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def first_existing(row: pd.Series, columns: list[str]) -> Any:
    for column in columns:
        if column in row.index and not pd.isna(row[column]):
            return row[column]
    return None


def first_existing_from_rows(rows: list[pd.Series], columns: list[str]) -> Any:
    """Look across static and daily rows for a value."""
    for row in rows:
        value = first_existing(row, columns)
        if value is not None:
            return value
    return None


def _cached_map_html(
    locations_csv: bytes,
    selected: str | None,
    focus: bool,
    osm_csv: bytes,
    gtfs_csv: bytes,
    osm_points_csv: bytes,
    transport_points_csv: bytes,
) -> tuple[str, tuple[str, ...], dict[str, object]]:
    locs = pd.read_csv(pd.io.common.BytesIO(locations_csv))
    osm = pd.read_csv(pd.io.common.BytesIO(osm_csv)) if osm_csv else pd.DataFrame()
    gtfs = pd.read_csv(pd.io.common.BytesIO(gtfs_csv)) if gtfs_csv else pd.DataFrame()
    osm_points = (
        pd.read_csv(pd.io.common.BytesIO(osm_points_csv))
        if osm_points_csv
        else pd.DataFrame()
    )
    transport_points = (
        pd.read_csv(pd.io.common.BytesIO(transport_points_csv))
        if transport_points_csv
        else pd.DataFrame()
    )
    fmap, warns, debug = build_folium_map(
        locs,
        selected,
        focus,
        osm,
        gtfs,
        osm_points,
        transport_points,
    )
    return folium_to_html(fmap), tuple(warns), debug


def metric_card(label: str, value: Any) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_restaurant_options(daily: pd.DataFrame, static: pd.DataFrame) -> pd.DataFrame:
    """Build one selector row per restaurant from whichever source is available."""
    source = daily if not daily.empty else static
    if source.empty or "restaurant_id" not in source.columns:
        return pd.DataFrame(columns=["restaurant_id", "restaurant_name", "label"])

    name_column = "restaurant_name" if "restaurant_name" in source.columns else None
    columns = ["restaurant_id"] + ([name_column] if name_column else [])
    options = source[columns].drop_duplicates("restaurant_id").copy()
    if "restaurant_name" not in options.columns:
        options["restaurant_name"] = options["restaurant_id"]
    options["label"] = options["restaurant_id"].astype(str) + " · " + options["restaurant_name"].astype(str)
    return options.sort_values("label")


def selected_static_row(
    restaurant_id: str,
    daily: pd.DataFrame,
    static: pd.DataFrame,
) -> pd.Series:
    """Prefer the static feature table; fall back to the first daily row."""
    if not static.empty and "restaurant_id" in static.columns:
        match = static[static["restaurant_id"].astype(str) == restaurant_id]
        if not match.empty:
            return match.iloc[0]

    if not daily.empty and "restaurant_id" in daily.columns:
        match = daily[daily["restaurant_id"].astype(str) == restaurant_id]
        if not match.empty:
            return match.iloc[0]

    return pd.Series(dtype="object")


def line_chart(df: pd.DataFrame, column: str, title: str, y_label: str) -> None:
    """Render one Plotly line chart if the selected signal is available."""
    if df.empty or column not in df.columns:
        st.info(f"{title} is not available in the current feature table.")
        return

    chart_df = df[["dt", column]].dropna().sort_values("dt")
    if chart_df.empty:
        st.info(f"{title} has no non-null values for this restaurant.")
        return

    fig = px.line(chart_df, x="dt", y=column, title=title)
    fig.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=44, b=10),
        xaxis_title="Date",
        yaxis_title=y_label,
    )
    st.plotly_chart(fig, use_container_width=True)


def show_source_health() -> None:
    with st.expander("Input file status", expanded=False):
        status_rows = [
            ("Daily context with events", DAILY_CONTEXT_CSV),
            ("Static location intelligence", STATIC_FEATURES_CSV),
            ("Event features", EVENT_FEATURES_CSV),
            ("GTFS features", GTFS_FEATURES_CSV),
            ("OSM features", OSM_FEATURES_CSV),
            ("OSM dashboard points", OSM_POINTS_CSV),
            ("Transport dashboard points", TRANSPORT_POINTS_CSV),
            ("BPE features", BPE_FEATURES_CSV),
        ]
        status_df = pd.DataFrame(
            {
                "input": [label for label, _ in status_rows],
                "status": [file_status(path) for _, path in status_rows],
                "path": [str(path.relative_to(BASE_DIR)) for _, path in status_rows],
            }
        )
        st.dataframe(status_df, use_container_width=True, hide_index=True)


daily_df = load_csv(DAILY_CONTEXT_CSV, parse_dates=["dt"])
static_df = load_csv(STATIC_FEATURES_CSV)
event_df = load_csv(EVENT_FEATURES_CSV, parse_dates=["dt"])
gtfs_df = load_csv(GTFS_FEATURES_CSV)
osm_df = load_csv(OSM_FEATURES_CSV)
bpe_df = load_csv(BPE_FEATURES_CSV)
osm_points_df, transport_points_df = load_dashboard_point_exports()


st.title("Restaurant Location Intelligence & Daily Context Feature Pipeline")
st.markdown(
    "This V1 demonstrates how restaurant addresses can be enriched with static "
    "geospatial context and dynamic daily signals for demand forecasting."
)
show_source_health()

if daily_df.empty:
    st.warning(
        "The daily context file is missing or empty. Run the pipeline first, then refresh this dashboard."
    )


restaurant_options = get_restaurant_options(daily_df, static_df)
restaurant_count = len(restaurant_options)
date_range = "—"
if not daily_df.empty and "dt" in daily_df.columns:
    date_range = f"{daily_df['dt'].min().date()} → {daily_df['dt'].max().date()}"

total_rows = len(daily_df)
feature_count = len(daily_df.columns) if not daily_df.empty else len(static_df.columns)
positive_event_rows = (
    int((daily_df["event_count_1km"].fillna(0) > 0).sum())
    if "event_count_1km" in daily_df.columns
    else 0
)

transport_source = daily_df if "transport_access_score" in daily_df.columns else static_df
average_transport = "—"
if not transport_source.empty and "transport_access_score" in transport_source.columns:
    by_restaurant_transport = transport_source.drop_duplicates("restaurant_id")[
        "transport_access_score"
    ]
    average_transport = value_or_dash(by_restaurant_transport.mean(), decimals=1)

st.subheader("Pipeline KPIs")
kpi_cols = st.columns(6)
with kpi_cols[0]:
    metric_card("Restaurants", f"{restaurant_count:,}")
with kpi_cols[1]:
    metric_card("Date range", date_range)
with kpi_cols[2]:
    metric_card("Restaurant-day rows", f"{total_rows:,}")
with kpi_cols[3]:
    metric_card("Columns / features", f"{feature_count:,}")
with kpi_cols[4]:
    metric_card("Rows with events within 1km", f"{positive_event_rows:,}")
with kpi_cols[5]:
    metric_card("Avg transport access score", average_transport)

st.subheader("Architecture Flow")
st.markdown(
    """
    <div class="flow-box">
    Restaurant address → geocoding → static spatial context → dynamic daily context → ML-ready restaurant-date table
    </div>
    """,
    unsafe_allow_html=True,
)

if not restaurant_options.empty:
    st.subheader("Source Coverage by Restaurant")
    id_to_name = dict(
        zip(
            restaurant_options["restaurant_id"].astype(str),
            restaurant_options["restaurant_name"].astype(str),
        )
    )
    coverage_table = build_restaurant_coverage_table(
        restaurant_options["restaurant_id"].astype(str).tolist(),
        id_to_name,
        static_df,
        daily_df,
    )
    st.dataframe(coverage_table, use_container_width=True, hide_index=True)

    st.markdown(
        """
        | Symbol | Meaning |
        |--------|---------|
        | ✅ Covered | Feature present for this restaurant with the current files |
        | ⚠️ Partial / source regional | Column exists but no nearby data — usually a regional extract gap |
        | ❌ Not covered | Required column missing from the generated feature table |
        """
    )
    st.markdown(COVERAGE_EXPLANATION)
    st.info(LYON_TRANSPORT_NOTE)

    regional_gaps = restaurant_needs_regional_sources(coverage_table)
    with st.expander("What is needed to make Lyon fully covered?", expanded=bool(regional_gaps)):
        st.markdown(
            "Restaurants with regional gaps in the current demo: "
            + (", ".join(regional_gaps) if regional_gaps else "_none detected_")
        )
        for item in LYON_EXPANSION_ITEMS:
            st.markdown(f"- {item}")

map_locations = restaurant_locations_df(static_df, daily_df)

st.subheader("Restaurant Explorer")
if restaurant_options.empty:
    st.info("No restaurants are available for selection yet.")
    selected_id = None
    selected_label = None
else:
    selected_label = st.selectbox(
        "Choose a restaurant",
        restaurant_options["label"].tolist(),
        index=0,
    )
    selected_id = str(
        restaurant_options.loc[
            restaurant_options["label"] == selected_label, "restaurant_id"
        ].iloc[0]
    )

map_focus_mode = st.radio(
    "Map view",
    options=["Focus on selected restaurant", "Overview (all restaurants)"],
    horizontal=True,
    help=f"Focus uses zoom {ZOOM_FOCUS} on the selected site; overview fits all restaurant markers in view.",
)
focus_selected = map_focus_mode == "Focus on selected restaurant"

st.subheader("Interactive Map")
if map_locations.empty:
    st.warning(
        "No latitude/longitude found. Run geocoding and the static feature pipeline, then refresh."
    )
else:
    map_html, map_warnings, map_debug = _cached_map_html(
        map_locations.to_csv(index=False).encode("utf-8"),
        selected_id,
        focus_selected,
        osm_df.to_csv(index=False).encode("utf-8") if not osm_df.empty else b"",
        gtfs_df.to_csv(index=False).encode("utf-8") if not gtfs_df.empty else b"",
        osm_points_df.to_csv(index=False).encode("utf-8") if not osm_points_df.empty else b"",
        transport_points_df.to_csv(index=False).encode("utf-8") if not transport_points_df.empty else b"",
    )
    map_component_key = (
        f"map_{selected_id or 'none'}_"
        f"{map_focus_mode.replace(' ', '_').replace('(', '').replace(')', '').lower()}"
    )
    # This Streamlit build does not expose key= on components.html, so the keyed
    # parent container carries the selection-specific identity for the map block.
    with st.container(key=map_component_key):
        components.html(
            f"<!-- {map_component_key} -->\n{map_html}",
            height=620,
            scrolling=False,
        )

    for warning in map_warnings:
        st.warning(warning)

    map_selected_id = str(map_debug.get("selected_restaurant_id", "") or "")
    if selected_id and map_selected_id and selected_id != map_selected_id:
        st.warning(
            f"Dropdown selected {selected_id}, but the map used {map_selected_id}. "
            "The map should be refreshed with the dropdown restaurant."
        )

    if focus_selected and selected_id:
        if int(map_debug.get("osm_rows_after_restaurant_filter", 0) or 0) == 0:
            st.warning("No point-level OSM rows matched the selected restaurant_id.")
        if int(map_debug.get("transport_rows_after_restaurant_filter", 0) or 0) == 0:
            st.warning("No point-level transport rows matched the selected restaurant_id.")

    if focus_selected and selected_id:
        map_detail = f"centered on {selected_label}, zoom ≈ {ZOOM_FOCUS}"
    elif len(map_locations) == 1:
        map_detail = f"single restaurant, zoom ≈ {ZOOM_FOCUS}"
    else:
        map_detail = f"fit to {len(map_locations)} restaurants (bounds + padding)"
    st.caption(f"Map: {map_focus_mode.lower()} — {map_detail}.")
    st.caption(
        "Map points depend on downloaded source coverage. In this V1, OSM/GTFS/event "
        "coverage follows the downloaded regional sources; Lyon transport uses TCL/SYTRAL stop JSON."
    )

    selected_map_row = pd.Series(dtype="object")
    if selected_id:
        selected_match = map_locations[
            map_locations["restaurant_id"].astype(str) == str(selected_id)
        ]
        if not selected_match.empty:
            selected_map_row = selected_match.iloc[0]

    with st.expander("Map debug / plotted points", expanded=True):
        debug_rows = [
            ("dropdown selected value", selected_label or "—"),
            ("selected_restaurant_id used by map", map_debug.get("selected_restaurant_id", "—")),
            ("selected restaurant name used by map", map_debug.get("selected_restaurant_name", "—")),
            ("selected city", map_debug.get("selected_city", "—")),
            ("map mode", map_focus_mode),
            ("selected latitude", map_debug.get("selected_latitude", selected_map_row.get("latitude", "—"))),
            ("selected longitude", map_debug.get("selected_longitude", selected_map_row.get("longitude", "—"))),
            ("restaurant marker popup text", map_debug.get("restaurant_marker_popup_text", "—")),
            ("total OSM point rows loaded", map_debug.get("total_osm_point_rows_loaded", 0)),
            ("OSM rows after restaurant filter", map_debug.get("osm_rows_after_restaurant_filter", 0)),
            ("OSM rows after numeric lat/lon cleanup", map_debug.get("osm_rows_after_numeric_lat_lon_cleanup", 0)),
            ("OSM rows actually plotted", map_debug.get("osm_rows_actually_plotted", 0)),
            ("total transport rows loaded", map_debug.get("total_transport_rows_loaded", 0)),
            ("transport rows after restaurant filter", map_debug.get("transport_rows_after_restaurant_filter", 0)),
            ("transport rows after numeric lat/lon cleanup", map_debug.get("transport_rows_after_numeric_lat_lon_cleanup", 0)),
            ("transport rows actually plotted", map_debug.get("transport_rows_actually_plotted", 0)),
            ("OSM source regions used", map_debug.get("osm_source_regions_used", "")),
            ("transport source names used", map_debug.get("transport_source_names_used", "")),
        ]
        st.dataframe(
            pd.DataFrame(debug_rows, columns=["field", "value"]),
            use_container_width=True,
            hide_index=True,
        )
        osm_sample = pd.DataFrame(map_debug.get("first_3_osm_points_plotted", []))
        transport_sample = pd.DataFrame(
            map_debug.get("first_3_transport_points_plotted", [])
        )
        st.markdown("First 3 OSM points plotted")
        if osm_sample.empty:
            st.caption("No OSM points plotted for the current map state.")
        else:
            st.dataframe(osm_sample, use_container_width=True, hide_index=True)
        st.markdown("First 3 transport points plotted")
        if transport_sample.empty:
            st.caption("No transport points plotted for the current map state.")
        else:
            st.dataframe(transport_sample, use_container_width=True, hide_index=True)

if selected_id:
    selected_daily = daily_df[daily_df["restaurant_id"].astype(str) == selected_id].copy()
    selected_static = selected_static_row(selected_id, daily_df, static_df)
    selected_daily_first = selected_daily.iloc[0] if not selected_daily.empty else pd.Series(dtype="object")
    selected_profile_rows = [selected_static, selected_daily_first]

    event_count_max = (
        selected_daily["event_count_1km"].max()
        if not selected_daily.empty and "event_count_1km" in selected_daily.columns
        else None
    )
    event_next_7d_max = (
        selected_daily["event_count_next_7d"].max()
        if not selected_daily.empty and "event_count_next_7d" in selected_daily.columns
        else None
    )

    detail_cols = st.columns(4)
    detail_metrics = [
        ("City", first_existing_from_rows(selected_profile_rows, ["city"])),
        ("Postal code", first_existing_from_rows(selected_profile_rows, ["postal_code"])),
        ("Population 500m", first_existing_from_rows(selected_profile_rows, ["population_500m"])),
        (
            "Competitors 500m",
            first_existing_from_rows(selected_profile_rows, ["competitor_restaurant_count_500m"]),
        ),
        ("Retail 500m", first_existing_from_rows(selected_profile_rows, ["retail_count_500m"])),
        ("Office services 500m", first_existing_from_rows(selected_profile_rows, ["office_services_count_500m"])),
        ("Transport access score", first_existing_from_rows(selected_profile_rows, ["transport_access_score"])),
        ("Nearest GTFS stop (m)", first_existing_from_rows(selected_profile_rows, ["nearest_gtfs_stop_m"])),
        ("Max event_count_1km", event_count_max),
        ("Max event_count_next_7d", event_next_7d_max),
    ]

    for index, (label, value) in enumerate(detail_metrics):
        with detail_cols[index % len(detail_cols)]:
            decimals = 1 if label in {"Transport access score", "Nearest GTFS stop (m)"} else 0
            metric_card(label, value_or_dash(value, decimals=decimals))

    st.subheader("Daily Timeline")
    chart_col_1, chart_col_2 = st.columns(2)
    with chart_col_1:
        line_chart(
            selected_daily,
            "weather_temperature_mean",
            "Temperature over time",
            "Mean temperature",
        )
        line_chart(
            selected_daily,
            "event_count_1km",
            "Events within 1km over time",
            "Events active today",
        )
    with chart_col_2:
        line_chart(
            selected_daily,
            "weather_precipitation_sum",
            "Precipitation over time",
            "Precipitation sum",
        )
        line_chart(
            selected_daily,
            "event_count_next_7d",
            "Upcoming nearby events over time",
            "Distinct events in next 7 days",
        )

    st.subheader("Context Table Preview")
    if selected_daily.empty:
        st.info("No daily rows found for the selected restaurant.")
    else:
        st.dataframe(selected_daily.head(50), use_container_width=True, hide_index=True)

st.subheader("Coverage / Limitations")
st.markdown(
    """
    - **France-wide (current files):** SIRENE, INSEE population, weather, public holidays, school vacations.
    - **Regional (current files):** OSM regions, GTFS / stop-point transport sources, and events; BPE depends on the downloaded file extent.
    - **Lyon transport:** TCL/SYTRAL stop-point JSON fallback is used because the direct GTFS download was protected.
    - See **Source Coverage by Restaurant** above for per-site status.
    - The architecture is reusable nationwide by adding regional OSM, GTFS, event, and BPE sources.
    """
)

st.subheader("Next Steps")
st.markdown(
    """
    - Add a real restaurant list.
    - Add national or regional OSM and GTFS coverage.
    - Add more event sources.
    - Validate features against sales or demand data.
    - Integrate into Praedixa Bronze / Silver / Gold.
    """
)

st.markdown(
    "<p class='small-muted'>Demo note: this dashboard is a presentation layer over the generated CSV feature tables, not a replacement for the pipeline scripts.</p>",
    unsafe_allow_html=True,
)
