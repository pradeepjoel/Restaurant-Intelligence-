"""
Build OpenStreetMap POI features around restaurants.

The OSM inputs are Geofabrik-style shapefile bundles. To stay memory efficient,
this script reads each relevant OSM layer through per-restaurant WGS84 bounding
boxes, then projects only the local subset to EPSG:2154 for meter-based buffers.

Run:
    python osm_poi_features.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely.geometry.base import BaseGeometry

BASE_DIR = Path(__file__).resolve().parent
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
DATA_SOURCES_DIR = BASE_DIR / "data_sources"
OUTPUT_CSV = BASE_DIR / "restaurant_osm_features.csv"
METADATA_JSON = BASE_DIR / "restaurant_osm_features_metadata.json"
DASHBOARD_OSM_POINTS_CSV = BASE_DIR / "dashboard_osm_points_near_restaurants.csv"

EPSG_WGS84 = 4326
EPSG_FRANCE_LAMBERT93 = 2154
BUFFER_RADII_M = (100, 500, 1000)
MAX_DASHBOARD_OSM_POINTS_PER_RESTAURANT = 1000

OSM_LAYERS = [
    "gis_osm_pois_free_1.shp",
    "gis_osm_pois_a_free_1.shp",
    "gis_osm_transport_free_1.shp",
    "gis_osm_transport_a_free_1.shp",
    "gis_osm_landuse_a_free_1.shp",
]

OUTPUT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "osm_poi_count_100m",
    "osm_poi_count_500m",
    "osm_poi_count_1000m",
    "osm_food_count_500m",
    "osm_transport_count_500m",
    "osm_leisure_count_500m",
    "osm_retail_count_500m",
    "osm_tourism_count_500m",
    "nearest_osm_transport_m",
    "nearest_osm_park_m",
    "nearest_osm_tourism_m",
    "nearest_osm_food_m",
    "osm_source_regions_used",
]

DASHBOARD_OSM_POINT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "poi_name",
    "poi_category",
    "latitude",
    "longitude",
    "distance_m",
    "source_region",
]

POI_CATEGORY_PRIORITY = [
    "transport",
    "tourism",
    "leisure",
    "retail",
    "restaurant_food",
    "cafes_bars",
    "parks_green",
    "education",
    "healthcare",
    "offices_business",
]

RETAIL_CLASSES = {
    "alcohol",
    "bakery",
    "beverages",
    "bicycle_shop",
    "bookshop",
    "butcher",
    "car_dealership",
    "chemist",
    "clothes",
    "computer_shop",
    "convenience",
    "doityourself",
    "florist",
    "furniture_shop",
    "gift_shop",
    "greengrocer",
    "jeweller",
    "kiosk",
    "mall",
    "mobile_phone_shop",
    "newsagent",
    "optician",
    "shoe_shop",
    "supermarket",
}

CATEGORY_CLASS_RULES = {
    "restaurant_food": {"restaurant", "fast_food", "food_court", "bakery"},
    "cafes_bars": {"cafe", "bar", "pub", "biergarten"},
    "tourism": {
        "attraction",
        "castle",
        "camp_site",
        "caravan_site",
        "guesthouse",
        "hostel",
        "hotel",
        "memorial",
        "motel",
        "museum",
        "picnic_site",
        "ruins",
        "tourist_info",
        "viewpoint",
        "zoo",
    },
    "leisure": {
        "arts_centre",
        "cinema",
        "community_centre",
        "fitness_centre",
        "library",
        "pitch",
        "playground",
        "sports_centre",
        "sports_hall",
        "stadium",
        "swimming_pool",
        "theatre",
        "track",
    },
    "retail": RETAIL_CLASSES,
    "transport": {
        "airport",
        "bus_station",
        "bus_stop",
        "ferry_terminal",
        "railway_halt",
        "railway_station",
        "taxi",
        "tram_stop",
    },
    "education": {"college", "kindergarten", "school", "university"},
    "healthcare": {"clinic", "dentist", "doctors", "hospital", "pharmacy"},
    "parks_green": {
        "allotments",
        "forest",
        "grass",
        "heath",
        "meadow",
        "nature_reserve",
        "orchard",
        "park",
        "recreation_ground",
        "scrub",
    },
    "offices_business": {
        "atm",
        "bank",
        "courthouse",
        "embassy",
        "fire_station",
        "police",
        "post_office",
        "town_hall",
    },
}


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


def _wgs84_bbox_for_restaurant(restaurant, radius_m: int = 1000) -> tuple[float, float, float, float]:
    """Create an EPSG:4326 bbox from a meter buffer around an EPSG:2154 point."""
    buffer_2154 = restaurant.geometry.buffer(radius_m)
    buffer_4326 = gpd.GeoSeries([buffer_2154], crs=EPSG_FRANCE_LAMBERT93).to_crs(
        EPSG_WGS84
    )
    return tuple(buffer_4326.total_bounds)


def _region_label_from_readme(path: Path) -> str:
    readme = path / "README"
    if readme.exists():
        text = readme.read_text(encoding="utf-8", errors="ignore").lower()
        if "rhone-alpes" in text or "rhône-alpes" in text:
            return "Rhone-Alpes"
        if "ile-de-france" in text or "île-de-france" in text:
            return "Ile-de-France"

    name = path.name.lower()
    if "rhone" in name or "rhône" in name:
        return "Rhone-Alpes"
    if "ile-de-france" in name or "idf" in name:
        return "Ile-de-France"
    if path == DATA_SOURCES_DIR:
        return "data_sources_root_osm"
    return path.name


def discover_osm_sources() -> list[dict[str, Any]]:
    """Find extracted OSM shapefile bundles in data_sources."""
    candidates = [DATA_SOURCES_DIR]
    candidates.extend(path for path in DATA_SOURCES_DIR.iterdir() if path.is_dir())

    sources: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        existing_layers = [layer for layer in OSM_LAYERS if (candidate / layer).exists()]
        if not existing_layers:
            continue
        sources.append(
            {
                "region": _region_label_from_readme(candidate),
                "path": candidate,
                "layers": existing_layers,
            }
        )

    return sorted(sources, key=lambda source: str(source["path"]))


def _source_layer_row_counts(osm_sources: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for source in osm_sources:
        region = str(source["region"])
        counts[region] = {}
        for layer_name in source["layers"]:
            path = Path(source["path"]) / layer_name
            if path.exists():
                counts[region][layer_name] = int(pyogrio.read_info(path)["features"])
    return counts


def _pointify_geometry(geom: BaseGeometry) -> BaseGeometry | None:
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in {"Point", "MultiPoint"}:
        return geom
    # Polygon POIs are represented by a point safely inside the geometry. This
    # makes counts behave like facility counts instead of area-overlap counts.
    return geom.representative_point()


def _category_flags(fclass: Any, source_layer: str) -> dict[str, bool]:
    cls = str(fclass or "").strip().lower()
    flags = {
        category: cls in classes
        for category, classes in CATEGORY_CLASS_RULES.items()
    }
    if "transport" in source_layer:
        flags["transport"] = flags["transport"] or cls in CATEGORY_CLASS_RULES["transport"]
    return flags


def _empty_osm_frame() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        columns=["source_region", "source_layer", "osm_id", "fclass", "name", "geometry"],
        crs=EPSG_WGS84,
    )


def _read_layer_bbox(
    source: dict[str, Any],
    layer_name: str,
    bbox_4326: tuple[float, float, float, float],
) -> gpd.GeoDataFrame:
    path = Path(source["path"]) / layer_name
    if not path.exists():
        return _empty_osm_frame()

    info = pyogrio.read_info(path)
    available_columns = set(info["fields"])
    columns = [c for c in ("osm_id", "fclass", "name", "type", "code") if c in available_columns]
    if "fclass" not in columns:
        return _empty_osm_frame()

    local = gpd.read_file(path, columns=columns, bbox=bbox_4326)
    if local.empty:
        return _empty_osm_frame()
    if local.crs is None:
        local = local.set_crs(EPSG_WGS84)

    local = local[~local.geometry.isna()].copy()
    local["geometry"] = local.geometry.apply(_pointify_geometry)
    local = local[~local.geometry.isna() & ~local.geometry.is_empty].copy()
    local["source_region"] = source["region"]
    local["source_layer"] = layer_name
    for category in CATEGORY_CLASS_RULES:
        local[f"category_{category}"] = local["fclass"].apply(
            lambda value, c=category, src=layer_name: _category_flags(value, src)[c]
        )
    local["any_category"] = local[[f"category_{c}" for c in CATEGORY_CLASS_RULES]].any(axis=1)
    local = local[local["any_category"]].copy()
    keep = ["source_region", "source_layer", "osm_id", "fclass", "name", "geometry", *[f"category_{c}" for c in CATEGORY_CLASS_RULES]]
    return local[keep]


def nearby_osm_for_restaurant(
    restaurant,
    osm_sources: list[dict[str, Any]] | None = None,
) -> gpd.GeoDataFrame:
    osm_sources = osm_sources if osm_sources is not None else discover_osm_sources()
    bbox = _wgs84_bbox_for_restaurant(restaurant, 1000)
    frames = [
        _read_layer_bbox(source, layer_name, bbox)
        for source in osm_sources
        for layer_name in source["layers"]
    ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return gpd.GeoDataFrame(columns=["geometry"], crs=EPSG_FRANCE_LAMBERT93)

    local = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=EPSG_WGS84)
    local = local.drop_duplicates(subset=["source_region", "source_layer", "osm_id", "fclass", "name"])
    return local.to_crs(EPSG_FRANCE_LAMBERT93)


def _nearest_distance(local: gpd.GeoDataFrame, category: str, restaurant_geom) -> float | None:
    if local.empty:
        return None
    subset = local[local[f"category_{category}"]]
    if subset.empty:
        return None
    distances = subset.distance(restaurant_geom)
    nearest = float(distances.min())
    if nearest > 1000:
        return None
    return round(nearest, 2)


def _poi_category(row: pd.Series) -> str:
    for category in POI_CATEGORY_PRIORITY:
        if bool(row.get(f"category_{category}", False)):
            return category
    return "other"


def _poi_name(row: pd.Series) -> str:
    name = row.get("name")
    if name is not None and str(name).strip() and str(name) != "nan":
        return str(name)
    fclass = row.get("fclass")
    if fclass is not None and str(fclass).strip() and str(fclass) != "nan":
        return str(fclass)
    return "OSM POI"


def _dashboard_osm_point_rows(
    restaurant: pd.Series,
    local_1000: gpd.GeoDataFrame,
) -> list[dict[str, Any]]:
    if local_1000.empty:
        return []

    points_2154 = local_1000.copy()
    points_2154["distance_m"] = points_2154.distance(restaurant.geometry)
    points_2154 = points_2154.sort_values("distance_m").head(
        MAX_DASHBOARD_OSM_POINTS_PER_RESTAURANT
    )
    points_4326 = points_2154.to_crs(EPSG_WGS84)

    rows: list[dict[str, Any]] = []
    for _, poi in points_4326.iterrows():
        rows.append(
            {
                "restaurant_id": restaurant["restaurant_id"],
                "restaurant_name": restaurant["restaurant_name"],
                "poi_name": _poi_name(poi),
                "poi_category": _poi_category(poi),
                "latitude": round(float(poi.geometry.y), 7),
                "longitude": round(float(poi.geometry.x), 7),
                "distance_m": round(float(poi["distance_m"]), 2),
                "source_region": poi.get("source_region"),
            }
        )
    return rows


def build_osm_features(restaurants: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    osm_sources = discover_osm_sources()
    if not osm_sources:
        raise FileNotFoundError("No OSM shapefile bundles were detected in data_sources.")

    print("OSM regions detected:")
    for source in osm_sources:
        print(f"  - {source['region']}: {source['path']}")

    rows: list[dict[str, Any]] = []
    dashboard_point_rows: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "restaurants_processed": int(len(restaurants)),
        "osm_source_regions_detected": [
            {
                "region": str(source["region"]),
                "path": str(Path(source["path"]).relative_to(BASE_DIR)),
                "layers": list(source["layers"]),
            }
            for source in osm_sources
        ],
        "source_layer_row_counts": _source_layer_row_counts(osm_sources),
        "per_restaurant_loaded_rows": {},
        "per_restaurant_classified_rows_1000m": {},
        "per_restaurant_source_regions_used": {},
        "category_mapping": {
            category: sorted(classes)
            for category, classes in CATEGORY_CLASS_RULES.items()
        },
    }

    for _, restaurant in restaurants.iterrows():
        rid = restaurant["restaurant_id"]
        name = restaurant["restaurant_name"]
        local = nearby_osm_for_restaurant(restaurant, osm_sources=osm_sources)
        print(f"{rid} {name}: {len(local):,} categorized OSM candidates in bbox")

        row: dict[str, Any] = {
            "restaurant_id": rid,
            "restaurant_name": name,
        }
        for radius_m in BUFFER_RADII_M:
            inside = local[local.within(restaurant.geometry.buffer(radius_m))] if not local.empty else local
            row[f"osm_poi_count_{radius_m}m"] = int(len(inside))
            if radius_m == 1000:
                metadata["per_restaurant_classified_rows_1000m"][rid] = int(len(inside))

        inside_500 = local[local.within(restaurant.geometry.buffer(500))] if not local.empty else local
        row["osm_food_count_500m"] = int(
            inside_500["category_restaurant_food"].sum() + inside_500["category_cafes_bars"].sum()
        ) if not inside_500.empty else 0
        row["osm_transport_count_500m"] = int(inside_500["category_transport"].sum()) if not inside_500.empty else 0
        row["osm_leisure_count_500m"] = int(inside_500["category_leisure"].sum()) if not inside_500.empty else 0
        row["osm_retail_count_500m"] = int(inside_500["category_retail"].sum()) if not inside_500.empty else 0
        row["osm_tourism_count_500m"] = int(inside_500["category_tourism"].sum()) if not inside_500.empty else 0

        local_1000 = local[local.within(restaurant.geometry.buffer(1000))] if not local.empty else local
        source_regions_used = (
            sorted(str(value) for value in local_1000["source_region"].dropna().unique())
            if not local_1000.empty and "source_region" in local_1000.columns
            else []
        )
        row["nearest_osm_transport_m"] = _nearest_distance(local_1000, "transport", restaurant.geometry)
        row["nearest_osm_park_m"] = _nearest_distance(local_1000, "parks_green", restaurant.geometry)
        row["nearest_osm_tourism_m"] = _nearest_distance(local_1000, "tourism", restaurant.geometry)
        food_subset = local_1000.copy()
        if not food_subset.empty:
            food_subset["category_food_combined"] = (
                food_subset["category_restaurant_food"] | food_subset["category_cafes_bars"]
            )
            food_subset = food_subset.rename(columns={"category_food_combined": "category_food"})
            row["nearest_osm_food_m"] = _nearest_distance(food_subset, "food", restaurant.geometry)
        else:
            row["nearest_osm_food_m"] = None

        row["osm_source_regions_used"] = "; ".join(source_regions_used) if source_regions_used else None
        metadata["per_restaurant_loaded_rows"][rid] = int(len(local))
        metadata["per_restaurant_source_regions_used"][rid] = source_regions_used
        dashboard_point_rows.extend(_dashboard_osm_point_rows(restaurant, local_1000))
        rows.append(row)

    features = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    dashboard_points = pd.DataFrame(
        dashboard_point_rows,
        columns=DASHBOARD_OSM_POINT_COLUMNS,
    )
    if not dashboard_points.empty:
        dashboard_points = dashboard_points.sort_values(
            ["restaurant_id", "distance_m", "poi_category", "poi_name"]
        )
    return features, dashboard_points, metadata


def run() -> tuple[Path, Path]:
    restaurants = load_restaurants_2154()
    print(f"Restaurants loaded: {len(restaurants):,}")
    features, dashboard_points, metadata = build_osm_features(restaurants)
    features.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {OUTPUT_CSV}")
    dashboard_points.to_csv(DASHBOARD_OSM_POINTS_CSV, index=False)
    print(f"Wrote {DASHBOARD_OSM_POINTS_CSV}")

    metadata["output_rows"] = int(len(features))
    metadata["output_columns"] = list(features.columns)
    metadata["dashboard_points_output"] = DASHBOARD_OSM_POINTS_CSV.name
    metadata["dashboard_points_rows"] = int(len(dashboard_points))
    metadata["sample_rows"] = features.head(10).where(pd.notna(features), None).to_dict(orient="records")
    METADATA_JSON.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {METADATA_JSON}")
    return OUTPUT_CSV, METADATA_JSON


if __name__ == "__main__":
    run()
