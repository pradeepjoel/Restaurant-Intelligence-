"""
Lightweight Folium maps for the Streamlit dashboard (presentation layer).

Reads point-level dashboard exports created by the OSM and transport feature
scripts. The modeling feature definitions stay in those scripts; this module
only controls how already-exported points are displayed.
"""

from __future__ import annotations

from pathlib import Path

import folium
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
DASHBOARD_OSM_POINTS_CSV = BASE_DIR / "dashboard_osm_points_near_restaurants.csv"
DASHBOARD_TRANSPORT_POINTS_CSV = BASE_DIR / "dashboard_transport_points_near_restaurants.csv"

ZOOM_FOCUS = 15
# Overview with multiple sites uses fit_bounds (not a fixed zoom).
OVERVIEW_BOUNDS_PADDING_PX = (48, 48)
MAX_OSM_POINTS_TO_PLOT = 300
MAX_TRANSPORT_POINTS_TO_PLOT = 200

CATEGORY_COLORS = {
    "restaurant_food": "orange",
    "cafes_bars": "darkred",
    "tourism": "purple",
    "leisure": "green",
    "retail": "cadetblue",
    "transport": "blue",
    "education": "lightblue",
    "healthcare": "red",
    "parks_green": "darkgreen",
    "offices_business": "gray",
    "gtfs_stop": "black",
}


def restaurant_locations_df(static_df: pd.DataFrame, daily_df: pd.DataFrame) -> pd.DataFrame:
    """One row per restaurant with WGS84 coordinates for mapping."""
    # Prefer the daily table because it usually carries city/postal metadata.
    # The latitude/longitude columns remain the single coordinate source.
    for source in (daily_df, static_df):
        if source.empty:
            continue
        needed = {"restaurant_id", "latitude", "longitude"}
        if not needed.issubset(source.columns):
            continue
        cols = [
            "restaurant_id",
            "restaurant_name",
            "city",
            "postal_code",
            "latitude",
            "longitude",
        ]
        cols = [c for c in cols if c in source.columns]
        out = source[cols].drop_duplicates("restaurant_id").copy()
        out = out.dropna(subset=["latitude", "longitude"])
        if not out.empty:
            if "restaurant_name" not in out.columns:
                out["restaurant_name"] = out["restaurant_id"]
            return out

    if GEOCODED_RESTAURANTS.exists():
        geo = pd.read_csv(GEOCODED_RESTAURANTS)
        if {"restaurant_id", "latitude", "longitude"}.issubset(geo.columns):
            cols = [
                "restaurant_id",
                "restaurant_name",
                "city",
                "postal_code",
                "latitude",
                "longitude",
            ]
            cols = [c for c in cols if c in geo.columns]
            return geo[cols].dropna(subset=["latitude", "longitude"])

    return pd.DataFrame(
        columns=["restaurant_id", "restaurant_name", "city", "latitude", "longitude"]
    )


def load_dashboard_point_exports() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load point-level map exports, returning empty frames if files are missing."""
    osm_points = (
        pd.read_csv(DASHBOARD_OSM_POINTS_CSV)
        if DASHBOARD_OSM_POINTS_CSV.exists()
        else pd.DataFrame()
    )
    transport_points = (
        pd.read_csv(DASHBOARD_TRANSPORT_POINTS_CSV)
        if DASHBOARD_TRANSPORT_POINTS_CSV.exists()
        else pd.DataFrame()
    )
    return osm_points, transport_points


def _filter_points(points: pd.DataFrame, restaurant_id: str | None) -> pd.DataFrame:
    if points.empty or not restaurant_id or "restaurant_id" not in points.columns:
        return pd.DataFrame()
    return points[points["restaurant_id"].astype(str) == str(restaurant_id)].copy()


def _clean_point_coordinates(points: pd.DataFrame) -> pd.DataFrame:
    """Coerce WGS84 point coordinates to numeric values and drop invalid rows."""
    if points.empty or "latitude" not in points.columns or "longitude" not in points.columns:
        return pd.DataFrame(columns=points.columns)

    cleaned = points.copy()
    cleaned["latitude"] = pd.to_numeric(cleaned["latitude"], errors="coerce")
    cleaned["longitude"] = pd.to_numeric(cleaned["longitude"], errors="coerce")
    return cleaned.dropna(subset=["latitude", "longitude"])


def _sort_by_distance(points: pd.DataFrame) -> pd.DataFrame:
    """Sort by distance_m when available; otherwise keep input order."""
    if points.empty or "distance_m" not in points.columns:
        return points
    sorted_points = points.copy()
    sorted_points["distance_m"] = pd.to_numeric(sorted_points["distance_m"], errors="coerce")
    return sorted_points.sort_values("distance_m", na_position="last")


def _records_for_debug(points: pd.DataFrame, columns: list[str]) -> list[dict[str, object]]:
    """Return a small JSON-safe sample of plotted points for Streamlit debug output."""
    if points.empty:
        return []

    available = [column for column in columns if column in points.columns]
    records: list[dict[str, object]] = []
    for record in points[available].head(3).to_dict("records"):
        clean_record: dict[str, object] = {}
        for key, value in record.items():
            if pd.isna(value):
                clean_record[key] = None
            elif hasattr(value, "item"):
                clean_record[key] = value.item()
            else:
                clean_record[key] = value
        records.append(clean_record)
    return records


def _clean_label(value: object, fallback: str) -> str:
    if value is None or pd.isna(value):
        return fallback
    text = str(value).strip()
    return text if text and text != "nan" else fallback


def _fit_overview_bounds(fmap: folium.Map, restaurants: pd.DataFrame) -> None:
    """Zoom the map to all restaurant coordinates with pixel padding."""
    lats = restaurants["latitude"].astype(float)
    lons = restaurants["longitude"].astype(float)
    bounds = [
        [float(lats.min()), float(lons.min())],
        [float(lats.max()), float(lons.max())],
    ]
    fmap.fit_bounds(bounds, padding=OVERVIEW_BOUNDS_PADDING_PX)


def coverage_warnings_for_restaurant(
    selected_id: str,
    osm_features: pd.DataFrame,
    gtfs_features: pd.DataFrame,
    osm_points_loaded: int,
    gtfs_points_loaded: int,
) -> list[str]:
    """Human-readable warnings when regional extracts have no nearby points."""
    warnings: list[str] = []

    if osm_features.empty or selected_id not in set(osm_features["restaurant_id"].astype(str)):
        warnings.append(
            "OSM feature table missing for this restaurant — POI layer may be empty."
        )
    else:
        row = osm_features[osm_features["restaurant_id"].astype(str) == selected_id].iloc[0]
        count = row.get("osm_poi_count_1000m", 0)
        if pd.isna(count) or float(count) == 0:
            warnings.append(
                "No OSM POIs within 1 km — likely outside the downloaded OSM regional extracts "
                f"(loaded {osm_points_loaded} points on map)."
            )

    if gtfs_features.empty or selected_id not in set(gtfs_features["restaurant_id"].astype(str)):
        warnings.append("GTFS feature table missing for this restaurant.")
    else:
        row = gtfs_features[gtfs_features["restaurant_id"].astype(str) == selected_id].iloc[0]
        count = row.get("gtfs_stop_count_1000m", 0)
        if pd.isna(count) or float(count) == 0:
            warnings.append(
                "No transport stops within 1 km — check regional GTFS or stop-point coverage "
                f"(loaded {gtfs_points_loaded} stops on map)."
            )

    if osm_points_loaded == 0 and gtfs_points_loaded == 0 and not warnings:
        warnings.append("No OSM or GTFS points loaded within 1 km of this restaurant.")

    return warnings


def build_folium_map(
    restaurants: pd.DataFrame,
    selected_id: str | None,
    focus_selected: bool,
    osm_features: pd.DataFrame | None = None,
    gtfs_features: pd.DataFrame | None = None,
    osm_points: pd.DataFrame | None = None,
    transport_points: pd.DataFrame | None = None,
) -> tuple[folium.Map, list[str], dict[str, object]]:
    """
    Build a presentation map.

    focus_selected=True: center/zoom on selected_id, show 500m buffer + nearby layers.
    focus_selected=False: overview — fit_bounds on all restaurants (or zoom 15 if only one).
    """
    osm_features = osm_features if osm_features is not None else pd.DataFrame()
    gtfs_features = gtfs_features if gtfs_features is not None else pd.DataFrame()
    osm_points = osm_points if osm_points is not None else pd.DataFrame()
    transport_points = transport_points if transport_points is not None else pd.DataFrame()
    selected_str = str(selected_id).strip() if selected_id else None
    warnings: list[str] = []
    debug: dict[str, object] = {
        "selected_restaurant_id": selected_str or "",
        "selected_restaurant_name": "",
        "selected_city": "",
        "selected_latitude": None,
        "selected_longitude": None,
        "restaurant_marker_popup_text": "",
        "total_osm_point_rows_loaded": int(len(osm_points)),
        "osm_rows_after_restaurant_filter": 0,
        "osm_rows_after_numeric_lat_lon_cleanup": 0,
        "osm_rows_actually_plotted": 0,
        "osm_points_plotted": 0,
        "total_transport_rows_loaded": int(len(transport_points)),
        "transport_rows_after_restaurant_filter": 0,
        "transport_rows_after_numeric_lat_lon_cleanup": 0,
        "transport_rows_actually_plotted": 0,
        "transport_stops_plotted": 0,
        "first_3_osm_points_plotted": [],
        "first_3_transport_points_plotted": [],
        "osm_source_regions_used": "",
        "transport_source_names_used": "",
    }

    if restaurants.empty:
        fmap = folium.Map(location=[46.6, 2.4], zoom_start=ZOOM_FOCUS)
        warnings.append("No restaurant coordinates available for mapping.")
        return fmap, warnings, debug

    restaurants = restaurants.copy()
    restaurants["restaurant_id"] = restaurants["restaurant_id"].astype(str)
    use_overview_bounds = False
    selected_row = pd.Series(dtype="object")

    if focus_selected and selected_id:
        match = restaurants[restaurants["restaurant_id"] == str(selected_str)]
        if match.empty:
            warnings.append(
                f"Selected restaurant_id {selected_str} was not found in restaurant coordinates."
            )
            focus_selected = False
        else:
            selected_row = match.iloc[0]
            center_lat = float(selected_row["latitude"])
            center_lon = float(selected_row["longitude"])
            zoom = ZOOM_FOCUS
            map_restaurants = match.head(1)
    else:
        if len(restaurants) == 1:
            center_lat = float(restaurants.iloc[0]["latitude"])
            center_lon = float(restaurants.iloc[0]["longitude"])
            zoom = ZOOM_FOCUS
        else:
            center_lat = float(restaurants["latitude"].mean())
            center_lon = float(restaurants["longitude"].mean())
            zoom = ZOOM_FOCUS  # placeholder until fit_bounds runs after layers are added
            use_overview_bounds = True
        map_restaurants = restaurants

    if selected_str:
        selected_debug_match = restaurants[restaurants["restaurant_id"] == selected_str]
        if not selected_debug_match.empty:
            selected_row = selected_debug_match.iloc[0]
            selected_name = _clean_label(
                selected_row.get("restaurant_name"), selected_str
            )
            selected_city = _clean_label(selected_row.get("city"), "")
            debug["selected_restaurant_name"] = selected_name
            debug["selected_city"] = selected_city
            debug["selected_latitude"] = float(selected_row["latitude"])
            debug["selected_longitude"] = float(selected_row["longitude"])
            debug["restaurant_marker_popup_text"] = f"{selected_str} · {selected_name}"

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="CartoDB positron",
        control_scale=True,
    )

    restaurants_group = folium.FeatureGroup(name="Restaurants", show=True)
    buffer_group = folium.FeatureGroup(name="500 m buffer", show=True)
    osm_group = folium.FeatureGroup(name="OSM POIs (within 1 km)", show=True)
    transport_group = folium.FeatureGroup(name="Transport stops (within 1 km)", show=True)

    for _, row in map_restaurants.iterrows():
        rid = str(row["restaurant_id"])
        lat = float(row["latitude"])
        lon = float(row["longitude"])
        name = _clean_label(row.get("restaurant_name"), rid)
        is_selected = selected_str is not None and rid == selected_str

        icon_color = "darkred" if is_selected or not focus_selected else "lightgray"
        restaurant_popup_text = f"{rid} · {name}"
        folium.Marker(
            [lat, lon],
            tooltip=f"{'★ ' if is_selected else ''}{restaurant_popup_text}",
            popup=restaurant_popup_text,
            icon=folium.Icon(
                color="red" if icon_color == "darkred" else icon_color,
                icon="cutlery" if is_selected or not focus_selected else "circle",
                prefix="fa",
            ),
        ).add_to(restaurants_group)

        if focus_selected and is_selected:
            folium.Circle(
                [lat, lon],
                radius=500,
                color="#d73027",
                fill=False,
                weight=2,
                tooltip=f"{name} — 500 m buffer",
            ).add_to(buffer_group)

    osm_loaded = 0
    transport_loaded = 0
    osm_plotted = 0
    transport_plotted = 0

    if focus_selected and selected_str:
        selected_osm_raw = _filter_points(osm_points, selected_str)
        selected_transport_raw = _filter_points(transport_points, selected_str)
        debug["osm_rows_after_restaurant_filter"] = int(len(selected_osm_raw))
        debug["transport_rows_after_restaurant_filter"] = int(len(selected_transport_raw))

        selected_osm_clean = _sort_by_distance(_clean_point_coordinates(selected_osm_raw))
        selected_transport_clean = _sort_by_distance(
            _clean_point_coordinates(selected_transport_raw)
        )
        debug["osm_rows_after_numeric_lat_lon_cleanup"] = int(len(selected_osm_clean))
        debug["transport_rows_after_numeric_lat_lon_cleanup"] = int(
            len(selected_transport_clean)
        )

        osm_loaded = len(selected_osm_clean)
        transport_loaded = len(selected_transport_clean)
        selected_osm_points = selected_osm_clean.head(MAX_OSM_POINTS_TO_PLOT)
        selected_transport_points = selected_transport_clean.head(
            MAX_TRANSPORT_POINTS_TO_PLOT
        )
        osm_plotted = len(selected_osm_points)
        transport_plotted = len(selected_transport_points)

        debug["osm_points_plotted"] = int(osm_plotted)
        debug["osm_rows_actually_plotted"] = int(osm_plotted)
        debug["transport_stops_plotted"] = int(transport_plotted)
        debug["transport_rows_actually_plotted"] = int(transport_plotted)

        if osm_loaded and "source_region" in selected_osm_clean.columns:
            debug["osm_source_regions_used"] = ", ".join(
                sorted(selected_osm_clean["source_region"].dropna().astype(str).unique())
            )
        if transport_loaded and "source_name" in selected_transport_clean.columns:
            debug["transport_source_names_used"] = ", ".join(
                sorted(selected_transport_clean["source_name"].dropna().astype(str).unique())
            )

        debug["first_3_osm_points_plotted"] = _records_for_debug(
            selected_osm_points,
            [
                "poi_name",
                "poi_category",
                "latitude",
                "longitude",
                "distance_m",
                "source_region",
            ],
        )
        debug["first_3_transport_points_plotted"] = _records_for_debug(
            selected_transport_points,
            ["stop_id", "stop_name", "latitude", "longitude", "distance_m", "source_name"],
        )

        for _, poi in selected_osm_points.iterrows():
            category = _clean_label(poi.get("poi_category"), "other")
            label = _clean_label(poi.get("poi_name"), "OSM POI")
            distance = poi.get("distance_m")
            tooltip = f"OSM {category}: {label}"
            if pd.notna(distance):
                tooltip += f" ({float(distance):.0f} m)"
            folium.CircleMarker(
                [float(poi["latitude"]), float(poi["longitude"])],
                radius=5,
                color="blue",
                fill=True,
                fill_color="blue",
                fill_opacity=0.8,
                weight=1,
                tooltip=tooltip,
            ).add_to(osm_group)

        for _, stop in selected_transport_points.iterrows():
            source = _clean_label(stop.get("source_name"), "transport")
            label = _clean_label(stop.get("stop_name"), _clean_label(stop.get("stop_id"), "stop"))
            distance = stop.get("distance_m")
            tooltip = f"{source}: {label}"
            if pd.notna(distance):
                tooltip += f" ({float(distance):.0f} m)"
            folium.CircleMarker(
                [float(stop["latitude"]), float(stop["longitude"])],
                radius=5,
                color="green",
                fill=True,
                fill_color="green",
                fill_opacity=0.8,
                weight=1,
                tooltip=tooltip,
            ).add_to(transport_group)

        warnings.extend(
            coverage_warnings_for_restaurant(
                selected_str, osm_features, gtfs_features, osm_loaded, transport_loaded
            )
        )

    restaurants_group.add_to(fmap)
    if focus_selected and selected_str:
        buffer_group.add_to(fmap)
        osm_group.add_to(fmap)
        transport_group.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)

    if use_overview_bounds and len(restaurants) > 1:
        _fit_overview_bounds(fmap, restaurants)

    return fmap, warnings, debug


def folium_to_html(fmap: folium.Map) -> str:
    """Return HTML snippet for st.components.v1.html."""
    return fmap.get_root().render()
