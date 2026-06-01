"""
Build transport accessibility features around restaurants.

Reads IDFM GTFS directly from the zip file when available, plus TCL/SYTRAL stop
points from JSON as a Lyon fallback. Stops are bbox-filtered before exact
EPSG:2154 distance calculations. The optional IDFM route count scans
stop_times.txt as a stream and only keeps trip IDs that serve nearby stops.

Run:
    python gtfs_transport_features.py
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import polars as pl

BASE_DIR = Path(__file__).resolve().parent
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
GTFS_ZIP = BASE_DIR / "data_sources" / "IDFM-gtfs.zip"
SYTRAL_STOPS_JSON = BASE_DIR / "data_sources" / "sytral_tcl_sytral.tclarret.json"
OUTPUT_CSV = BASE_DIR / "restaurant_gtfs_features.csv"
METADATA_JSON = BASE_DIR / "restaurant_gtfs_features_metadata.json"
DASHBOARD_TRANSPORT_POINTS_CSV = BASE_DIR / "dashboard_transport_points_near_restaurants.csv"

EPSG_WGS84 = 4326
EPSG_FRANCE_LAMBERT93 = 2154
MAX_DASHBOARD_TRANSPORT_POINTS_PER_RESTAURANT = 500

OUTPUT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "nearest_gtfs_stop_m",
    "gtfs_stop_count_300m",
    "gtfs_stop_count_500m",
    "gtfs_stop_count_1000m",
    "unique_route_count_500m",
    "transport_access_score",
]

DASHBOARD_TRANSPORT_POINT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "stop_id",
    "stop_name",
    "latitude",
    "longitude",
    "distance_m",
    "source_name",
]

STOP_SCHEMA = {
    "stop_id": pl.String,
    "stop_name": pl.String,
    "stop_lon": pl.Float64,
    "stop_lat": pl.Float64,
    "source_name": pl.String,
    "route_ids": pl.String,
}


def load_restaurants_2154() -> gpd.GeoDataFrame:
    if not GEOCODED_RESTAURANTS.exists():
        raise FileNotFoundError(f"{GEOCODED_RESTAURANTS} not found.")
    df = pd.read_csv(GEOCODED_RESTAURANTS)
    geometry = gpd.points_from_xy(df["longitude"], df["latitude"], crs=EPSG_WGS84)
    return gpd.GeoDataFrame(df, geometry=geometry, crs=EPSG_WGS84).to_crs(
        EPSG_FRANCE_LAMBERT93
    )


def _wgs84_bbox_for_restaurant(restaurant, radius_m: int = 1000) -> tuple[float, float, float, float]:
    buffer_2154 = restaurant.geometry.buffer(radius_m)
    buffer_4326 = gpd.GeoSeries([buffer_2154], crs=EPSG_FRANCE_LAMBERT93).to_crs(
        EPSG_WGS84
    )
    return tuple(buffer_4326.total_bounds)


def _empty_stops() -> pl.DataFrame:
    return pl.DataFrame(schema=STOP_SCHEMA)


def load_idfm_gtfs_stops() -> pl.DataFrame:
    if not GTFS_ZIP.exists():
        return _empty_stops()

    with zipfile.ZipFile(GTFS_ZIP) as zf:
        with zf.open("stops.txt") as f:
            stops = pl.read_csv(
                f,
                columns=["stop_id", "stop_name", "stop_lon", "stop_lat", "location_type"],
                schema_overrides={
                    "stop_id": pl.String,
                    "stop_name": pl.String,
                    "stop_lon": pl.Float64,
                    "stop_lat": pl.Float64,
                    "location_type": pl.Int64,
                },
            )
    return (
        stops.filter(
            (pl.col("location_type") == 0)
            & pl.col("stop_lon").is_not_null()
            & pl.col("stop_lat").is_not_null()
        )
        .select(
            pl.col("stop_id"),
            pl.col("stop_name"),
            pl.col("stop_lon"),
            pl.col("stop_lat"),
            pl.lit("idfm_gtfs").alias("source_name"),
            pl.lit(None, dtype=pl.String).alias("route_ids"),
        )
    )


def _safe_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_sytral_routes(value: Any) -> str | None:
    if value in (None, ""):
        return None

    routes = set()
    for part in str(value).split(","):
        route = part.strip().split(":", 1)[0].strip()
        if route:
            routes.add(route)
    return ";".join(sorted(routes)) if routes else None


def load_sytral_stops() -> pl.DataFrame:
    if not SYTRAL_STOPS_JSON.exists():
        return _empty_stops()

    data = json.loads(SYTRAL_STOPS_JSON.read_text(encoding="utf-8"))
    features = data.get("features", []) if isinstance(data, dict) else []
    rows: list[dict[str, Any]] = []

    for feature in features:
        if not isinstance(feature, dict):
            continue
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates") or []
        if len(coordinates) < 2:
            continue

        lon = _safe_float(coordinates[0])
        lat = _safe_float(coordinates[1])
        if lon is None or lat is None:
            continue

        properties = feature.get("properties") or {}
        raw_id = properties.get("id") or properties.get("gid") or feature.get("id")
        rows.append(
            {
                "stop_id": f"sytral_{raw_id}",
                "stop_name": str(properties.get("nom") or raw_id or "TCL stop"),
                "stop_lon": lon,
                "stop_lat": lat,
                "source_name": "sytral_tcl_json",
                "route_ids": _parse_sytral_routes(properties.get("desserte")),
            }
        )

    if not rows:
        return _empty_stops()
    return pl.DataFrame(rows, schema=STOP_SCHEMA)


def load_gtfs_stops() -> pl.DataFrame:
    """Load all available normalized transport stop sources."""
    frames = [load_idfm_gtfs_stops(), load_sytral_stops()]
    frames = [frame for frame in frames if not frame.is_empty()]
    if not frames:
        return _empty_stops()
    return pl.concat(frames, how="vertical").unique(subset=["stop_id", "source_name"])


def _local_stops_2154(stops: pl.DataFrame, restaurant) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = _wgs84_bbox_for_restaurant(restaurant, 1000)
    local = stops.filter(
        (pl.col("stop_lon") >= minx)
        & (pl.col("stop_lon") <= maxx)
        & (pl.col("stop_lat") >= miny)
        & (pl.col("stop_lat") <= maxy)
    )
    if local.is_empty():
        return gpd.GeoDataFrame(
            columns=["stop_id", "stop_name", "source_name", "route_ids"],
            geometry=[],
            crs=EPSG_FRANCE_LAMBERT93,
        )

    pdf = local.to_pandas()
    geometry = gpd.points_from_xy(pdf["stop_lon"], pdf["stop_lat"], crs=EPSG_WGS84)
    return gpd.GeoDataFrame(pdf, geometry=geometry, crs=EPSG_WGS84).to_crs(
        EPSG_FRANCE_LAMBERT93
    )


def _transport_score(stop_count_300m: int, stop_count_500m: int, route_count_500m: int) -> float:
    """Small explainable score for demos; not a calibrated demand model feature."""
    return round(min(100.0, stop_count_300m * 5 + stop_count_500m * 1.5 + route_count_500m * 3), 2)


def _dashboard_transport_point_rows(
    restaurant: pd.Series,
    within_1000: gpd.GeoDataFrame,
    distances: pd.Series,
) -> list[dict[str, Any]]:
    if within_1000.empty:
        return []

    stops_2154 = within_1000.copy()
    stops_2154["distance_m"] = distances.loc[within_1000.index]
    stops_2154 = stops_2154.sort_values("distance_m").head(
        MAX_DASHBOARD_TRANSPORT_POINTS_PER_RESTAURANT
    )
    stops_4326 = stops_2154.to_crs(EPSG_WGS84)

    rows: list[dict[str, Any]] = []
    for _, stop in stops_4326.iterrows():
        rows.append(
            {
                "restaurant_id": restaurant["restaurant_id"],
                "restaurant_name": restaurant["restaurant_name"],
                "stop_id": stop.get("stop_id"),
                "stop_name": stop.get("stop_name"),
                "latitude": round(float(stop.geometry.y), 7),
                "longitude": round(float(stop.geometry.x), 7),
                "distance_m": round(float(stop["distance_m"]), 2),
                "source_name": stop.get("source_name"),
            }
        )
    return rows


def _scan_stop_times_for_nearby_trips(nearby_stop_ids: set[str]) -> tuple[dict[str, set[str]], dict[str, int]]:
    stop_to_trip_ids: dict[str, set[str]] = defaultdict(set)
    stats = {
        "stop_times_rows_scanned": 0,
        "stop_times_rows_matched": 0,
    }
    if not nearby_stop_ids:
        return stop_to_trip_ids, stats
    if not GTFS_ZIP.exists():
        return stop_to_trip_ids, stats

    with zipfile.ZipFile(GTFS_ZIP) as zf:
        with zf.open("stop_times.txt") as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            reader = csv.reader(text)
            header = next(reader)
            trip_idx = header.index("trip_id")
            stop_idx = header.index("stop_id")

            for row in reader:
                stats["stop_times_rows_scanned"] += 1
                if len(row) <= max(trip_idx, stop_idx):
                    continue
                stop_id = row[stop_idx]
                if stop_id in nearby_stop_ids:
                    stop_to_trip_ids[stop_id].add(row[trip_idx])
                    stats["stop_times_rows_matched"] += 1
                if stats["stop_times_rows_scanned"] % 2_000_000 == 0:
                    print(
                        "  scanned "
                        f"{stats['stop_times_rows_scanned']:,} stop_times rows; "
                        f"matched {stats['stop_times_rows_matched']:,}"
                    )
    return stop_to_trip_ids, stats


def _route_ids_for_trips(trip_ids: set[str]) -> tuple[dict[str, str], int]:
    if not trip_ids:
        return {}, 0
    if not GTFS_ZIP.exists():
        return {}, 0

    with zipfile.ZipFile(GTFS_ZIP) as zf:
        with zf.open("trips.txt") as f:
            trips = pl.read_csv(
                f,
                columns=["trip_id", "route_id"],
                schema_overrides={"trip_id": pl.String, "route_id": pl.String},
            ).filter(pl.col("trip_id").is_in(list(trip_ids)))
        with zf.open("routes.txt") as f:
            routes = pl.read_csv(
                f,
                columns=["route_id"],
                schema_overrides={"route_id": pl.String},
            )

    valid_route_ids = set(routes["route_id"].to_list())
    trip_to_route = {
        row["trip_id"]: row["route_id"]
        for row in trips.to_dicts()
        if row["route_id"] in valid_route_ids
    }
    return trip_to_route, len(valid_route_ids)


def build_gtfs_features(restaurants: gpd.GeoDataFrame, stops: pl.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dashboard_point_rows: list[dict[str, Any]] = []
    stop_ids_500m_by_restaurant: dict[str, set[str]] = {}
    sytral_route_ids_by_restaurant: dict[str, set[str]] = {}
    nearby_idfm_stop_ids: set[str] = set()
    source_counts = (
        stops.group_by("source_name").len().sort("source_name").to_dicts()
        if not stops.is_empty()
        else []
    )
    metadata: dict[str, Any] = {
        "restaurants_processed": int(len(restaurants)),
        "transport_sources_detected": source_counts,
        "stops_after_source_filters": int(stops.height),
        "nearby_stop_ids_500m": {},
        "nearby_stop_ids_500m_by_source": {},
    }

    for _, restaurant in restaurants.iterrows():
        rid = restaurant["restaurant_id"]
        name = restaurant["restaurant_name"]
        local = _local_stops_2154(stops, restaurant)
        if local.empty:
            distances = pd.Series(dtype="float64")
            within_300 = within_500 = within_1000 = local
        else:
            distances = local.distance(restaurant.geometry)
            within_300 = local[distances <= 300]
            within_500 = local[distances <= 500]
            within_1000 = local[distances <= 1000]
            dashboard_point_rows.extend(
                _dashboard_transport_point_rows(restaurant, within_1000, distances)
            )

        stop_ids_500m = set(within_500["stop_id"].astype(str).tolist()) if not within_500.empty else set()
        idfm_stop_ids_500m = (
            set(within_500.loc[within_500["source_name"] == "idfm_gtfs", "stop_id"].astype(str).tolist())
            if not within_500.empty and "source_name" in within_500.columns
            else set()
        )
        stop_ids_500m_by_restaurant[rid] = idfm_stop_ids_500m
        nearby_idfm_stop_ids.update(idfm_stop_ids_500m)

        sytral_routes: set[str] = set()
        if not within_500.empty and "route_ids" in within_500.columns:
            route_values = within_500.loc[
                within_500["source_name"] == "sytral_tcl_json", "route_ids"
            ].dropna()
            for value in route_values:
                sytral_routes.update(route for route in str(value).split(";") if route)
        sytral_route_ids_by_restaurant[rid] = sytral_routes

        metadata["nearby_stop_ids_500m"][rid] = len(stop_ids_500m)
        metadata["nearby_stop_ids_500m_by_source"][rid] = (
            within_500.groupby("source_name")["stop_id"].count().to_dict()
            if not within_500.empty and "source_name" in within_500.columns
            else {}
        )

        nearest = None
        if not distances.empty:
            nearest_distance = float(distances.min())
            if nearest_distance <= 1000:
                nearest = round(nearest_distance, 2)

        row = {
            "restaurant_id": rid,
            "restaurant_name": name,
            "nearest_gtfs_stop_m": nearest,
            "gtfs_stop_count_300m": int(len(within_300)),
            "gtfs_stop_count_500m": int(len(within_500)),
            "gtfs_stop_count_1000m": int(len(within_1000)),
            "unique_route_count_500m": 0,
            "transport_access_score": 0.0,
        }
        rows.append(row)
        print(
            f"{rid} {name}: {row['gtfs_stop_count_500m']:,} transport stops within 500m; "
            f"{row['gtfs_stop_count_1000m']:,} within 1000m; "
            f"sources={metadata['nearby_stop_ids_500m_by_source'][rid]}"
        )

    print(f"Nearby IDFM GTFS stop IDs for route scan: {len(nearby_idfm_stop_ids):,}")
    stop_to_trip_ids, stop_time_stats = _scan_stop_times_for_nearby_trips(nearby_idfm_stop_ids)
    all_trip_ids = {trip_id for trips in stop_to_trip_ids.values() for trip_id in trips}
    print(f"Nearby trip IDs found in stop_times: {len(all_trip_ids):,}")
    trip_to_route, total_routes = _route_ids_for_trips(all_trip_ids)

    for row in rows:
        rid = row["restaurant_id"]
        trip_ids = {
            trip_id
            for stop_id in stop_ids_500m_by_restaurant[rid]
            for trip_id in stop_to_trip_ids.get(stop_id, set())
        }
        route_ids = {
            trip_to_route[trip_id]
            for trip_id in trip_ids
            if trip_id in trip_to_route
        }
        route_ids.update(sytral_route_ids_by_restaurant.get(rid, set()))
        row["unique_route_count_500m"] = int(len(route_ids))
        row["transport_access_score"] = _transport_score(
            row["gtfs_stop_count_300m"],
            row["gtfs_stop_count_500m"],
            row["unique_route_count_500m"],
        )

    metadata.update(stop_time_stats)
    metadata["nearby_trip_ids"] = int(len(all_trip_ids))
    metadata["idfm_gtfs_total_routes"] = int(total_routes)
    features = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    dashboard_points = pd.DataFrame(
        dashboard_point_rows,
        columns=DASHBOARD_TRANSPORT_POINT_COLUMNS,
    )
    if not dashboard_points.empty:
        dashboard_points = dashboard_points.sort_values(
            ["restaurant_id", "distance_m", "stop_name", "stop_id"]
        )
    return features, dashboard_points, metadata


def run() -> tuple[Path, Path]:
    restaurants = load_restaurants_2154()
    stops = load_gtfs_stops()
    print(f"Restaurants loaded: {len(restaurants):,}")
    print(f"Transport stops loaded after source filters: {stops.height:,}")
    if not stops.is_empty():
        print("Transport sources detected:")
        for row in stops.group_by("source_name").len().sort("source_name").to_dicts():
            print(f"  - {row['source_name']}: {row['len']:,} stops")

    features, dashboard_points, metadata = build_gtfs_features(restaurants, stops)
    features.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {OUTPUT_CSV}")
    dashboard_points.to_csv(DASHBOARD_TRANSPORT_POINTS_CSV, index=False)
    print(f"Wrote {DASHBOARD_TRANSPORT_POINTS_CSV}")

    metadata["output_rows"] = int(len(features))
    metadata["output_columns"] = list(features.columns)
    metadata["dashboard_points_output"] = DASHBOARD_TRANSPORT_POINTS_CSV.name
    metadata["dashboard_points_rows"] = int(len(dashboard_points))
    metadata["sample_rows"] = features.head(10).where(pd.notna(features), None).to_dict(orient="records")
    METADATA_JSON.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {METADATA_JSON}")
    return OUTPUT_CSV, METADATA_JSON


if __name__ == "__main__":
    run()
