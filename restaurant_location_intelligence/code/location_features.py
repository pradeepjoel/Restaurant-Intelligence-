"""
Build static location features around geocoded restaurants (V2).

- Restaurants: WGS84 (EPSG:4326) from BAN geocoding
- Buffers & Sirene x/y: EPSG:2154 (Lambert-93) for meter-accurate distances
- Carreaux grid cells: decoded from idcar_200m (EPSG:3035) then reprojected to 2154

Large files are pre-filtered with DuckDB bounding boxes before GeoPandas joins.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point, Polygon, box
from shapely.ops import transform as shapely_transform

# Lambert-93: official French projected CRS — buffer(100) means 100 meters.
# WGS84 degrees are not meters; always project to EPSG:2154 before buffers.
EPSG_WGS84 = 4326
EPSG_FRANCE_LAMBERT93 = 2154
EPSG_INSEE_GRID = 3035  # CRS used in idcar_200m cell codes

BASE_DIR = Path(__file__).resolve().parent
SIRENE_PARQUET = BASE_DIR / "GeolocalisationEtablissement_Sirene_pour_etudes_statistiques_utf8.parquet"
CARREAUX_CSV = BASE_DIR / "carreaux_200m_met (5).csv"
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
FEATURES_OUTPUT = BASE_DIR / "restaurant_location_features.csv"

BUFFER_RADII_M = (100, 500, 1000)
MAX_BUFFER_M = max(BUFFER_RADII_M)
BBOX_PADDING_M = 50  # extra margin on DuckDB bbox filters
CARREAUX_CELL_SIZE_M = 200

FEATURE_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "latitude",
    "longitude",
    "establishment_count_100m",
    "establishment_count_500m",
    "establishment_count_1000m",
    "population_100m",
    "population_500m",
    "population_1000m",
    "population_grid_cells_100m",
    "population_grid_cells_500m",
    "population_grid_cells_1000m",
]

IDCAR_PATTERN = re.compile(r"CRS3035RES200mN(\d+)E(\d+)")

_transformer_3035_to_2154 = Transformer.from_crs(
    EPSG_INSEE_GRID, EPSG_FRANCE_LAMBERT93, always_xy=True
)


def _quote_path(path: Path) -> str:
    return str(path).replace("'", "''")


def load_geocoded_restaurants(path: Path = GEOCODED_RESTAURANTS) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python geocode_restaurants.py"
        )
    df = pd.read_csv(path)
    for col in ("latitude", "longitude"):
        if col not in df.columns:
            raise ValueError(f"geocoded_restaurants.csv missing column: {col}")

    geometry = gpd.points_from_xy(df["longitude"], df["latitude"], crs=EPSG_WGS84)
    # EPSG:2154 required for meter-based buffers (see module docstring).
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=EPSG_WGS84)
    return gdf.to_crs(EPSG_FRANCE_LAMBERT93)


def _restaurant_bbox_2154(point) -> tuple[float, float, float, float]:
    """Bounding box around one restaurant plus the largest buffer (+ padding)."""
    buffered = point.buffer(MAX_BUFFER_M + BBOX_PADDING_M)
    return buffered.bounds  # minx, miny, maxx, maxy


def _bbox_3035_from_2154(
    minx: float, miny: float, maxx: float, maxy: float,
) -> tuple[float, float, float, float]:
    """Convert a Lambert-93 bbox to EPSG:3035 for filtering carreaux grid IDs."""
    transformer = Transformer.from_crs(
        EPSG_FRANCE_LAMBERT93, EPSG_INSEE_GRID, always_xy=True
    )
    corners = [
        transformer.transform(minx, miny),
        transformer.transform(maxx, miny),
        transformer.transform(maxx, maxy),
        transformer.transform(minx, maxy),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    pad = 200  # one extra 200m cell margin in 3035 coordinates
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def load_sirene_subset_bbox(
    bbox_2154: tuple[float, float, float, float],
    con: duckdb.DuckDBPyConnection | None = None,
) -> gpd.GeoDataFrame:
    """Load Sirene points in Lambert-93 within a bounding box (not the full 37M rows)."""
    minx, miny, maxx, maxy = bbox_2154
    path = _quote_path(SIRENE_PARQUET)
    own_con = con is None
    con = con or duckdb.connect()

    df = con.execute(
        f"""
        SELECT x, y
        FROM read_parquet('{path}')
        WHERE x IS NOT NULL AND y IS NOT NULL
          AND x BETWEEN {minx} AND {maxx}
          AND y BETWEEN {miny} AND {maxy}
        """
    ).fetchdf()

    if own_con:
        con.close()

    if df.empty:
        return gpd.GeoDataFrame(columns=["x", "y"], geometry=[], crs=EPSG_FRANCE_LAMBERT93)

    geometry = [Point(xy) for xy in zip(df["x"], df["y"])]
    return gpd.GeoDataFrame(df, geometry=geometry, crs=EPSG_FRANCE_LAMBERT93)


def parse_idcar_sw_corner(idcar_200m: str) -> tuple[int, int] | None:
    """South-west cell corner from INSEE idcar_200m string in EPSG:3035."""
    match = IDCAR_PATTERN.match(idcar_200m)
    if not match:
        return None
    n_sw = int(match.group(1))
    e_sw = int(match.group(2))
    return n_sw, e_sw


def _cell_polygon_2154(n_sw: int, e_sw: int):
    """Reconstruct one 200m EPSG:3035 carreau and reproject it to EPSG:2154."""
    size = CARREAUX_CELL_SIZE_M
    cell_3035 = Polygon(
        [
            (e_sw, n_sw),
            (e_sw + size, n_sw),
            (e_sw + size, n_sw + size),
            (e_sw, n_sw + size),
        ]
    )
    return shapely_transform(_transformer_3035_to_2154.transform, cell_3035)


def load_carreaux_subset_bbox(
    bbox_2154: tuple[float, float, float, float],
    con: duckdb.DuckDBPyConnection | None = None,
) -> gpd.GeoDataFrame:
    """
    Load INSEE 200m carreaux intersecting a local Lambert-93 bbox.

    DuckDB filters rows by EPSG:3035 grid ID coordinates so the full CSV is never
    loaded into pandas. Cell polygons are reconstructed only for that local subset.
    """
    minx_3035, miny_3035, maxx_3035, maxy_3035 = _bbox_3035_from_2154(*bbox_2154)
    path = _quote_path(CARREAUX_CSV)
    own_con = con is None
    con = con or duckdb.connect()

    # Parse N/E from idcar_200m in SQL to avoid loading the full 2.3M-row CSV into pandas.
    df = con.execute(
        f"""
        WITH parsed AS (
            SELECT
                idcar_200m,
                TRY_CAST(ind AS DOUBLE) AS ind,
                TRY_CAST(regexp_extract(idcar_200m, 'N([0-9]+)', 1) AS BIGINT) AS n_sw,
                TRY_CAST(regexp_extract(idcar_200m, 'E([0-9]+)', 1) AS BIGINT) AS e_sw
            FROM read_csv_auto('{path}')
            WHERE idcar_200m IS NOT NULL
        )
        SELECT idcar_200m, COALESCE(ind, 0.0) AS ind, n_sw, e_sw
        FROM parsed
        WHERE n_sw BETWEEN {int(miny_3035)} AND {int(maxy_3035)}
          AND e_sw BETWEEN {int(minx_3035)} AND {int(maxx_3035)}
        """
    ).fetchdf()

    if own_con:
        con.close()

    if df.empty:
        return gpd.GeoDataFrame(
            columns=["idcar_200m", "ind", "cell_area_m2"],
            geometry=[],
            crs=EPSG_FRANCE_LAMBERT93,
        )

    bbox_geom = box(*bbox_2154)
    records = []
    geometries = []
    for _, row in df.iterrows():
        n_sw = row["n_sw"]
        e_sw = row["e_sw"]
        if pd.isna(n_sw) or pd.isna(e_sw):
            parsed = parse_idcar_sw_corner(str(row["idcar_200m"]))
            if parsed is None:
                continue
            n_sw, e_sw = parsed
        cell = _cell_polygon_2154(int(n_sw), int(e_sw))
        if cell.is_empty or not cell.intersects(bbox_geom):
            continue
        records.append(
            {
                "idcar_200m": row["idcar_200m"],
                "ind": float(row["ind"]) if pd.notna(row["ind"]) else 0.0,
                "cell_area_m2": float(cell.area),
            }
        )
        geometries.append(cell)

    if not records:
        return gpd.GeoDataFrame(
            columns=["idcar_200m", "ind", "cell_area_m2"],
            geometry=[],
            crs=EPSG_FRANCE_LAMBERT93,
        )

    return gpd.GeoDataFrame(records, geometry=geometries, crs=EPSG_FRANCE_LAMBERT93)


def _count_points_in_buffer(
    points: gpd.GeoDataFrame,
    buffer_geom,
) -> int:
    if points.empty:
        return 0
    return int(points.within(buffer_geom).sum())


def _area_weighted_population_in_buffer(
    carreaux: gpd.GeoDataFrame,
    buffer_geom,
) -> tuple[float, int]:
    """
    V2: area-weighted population from INSEE 200m grid cells.

    weighted_population = sum(ind * intersection_area / cell_area)
    """
    if carreaux.empty:
        return 0.0, 0

    candidates = carreaux[carreaux.intersects(buffer_geom)]
    if candidates.empty:
        return 0.0, 0

    weighted_population = 0.0
    intersecting_cells = 0
    for _, cell in candidates.iterrows():
        cell_area = float(cell["cell_area_m2"])
        if cell_area <= 0:
            continue
        intersection_area = float(cell.geometry.intersection(buffer_geom).area)
        if intersection_area <= 0:
            continue
        weighted_population += float(cell["ind"]) * (intersection_area / cell_area)
        intersecting_cells += 1

    return float(weighted_population), intersecting_cells


def _features_for_restaurant(
    restaurant: gpd.GeoSeries,
    sirene_points: gpd.GeoDataFrame,
    carreaux_cells: gpd.GeoDataFrame,
) -> dict:
    point = restaurant.geometry
    features = {
        "restaurant_id": restaurant["restaurant_id"],
        "restaurant_name": restaurant["restaurant_name"],
        "latitude": restaurant["latitude"],
        "longitude": restaurant["longitude"],
    }

    for radius_m in BUFFER_RADII_M:
        # buffer() in EPSG:2154 returns meters.
        buf = point.buffer(radius_m)
        suffix = f"{radius_m}m"
        features[f"establishment_count_{suffix}"] = _count_points_in_buffer(
            sirene_points, buf
        )
        weighted_population, grid_cells = _area_weighted_population_in_buffer(
            carreaux_cells, buf
        )
        features[f"population_{suffix}"] = weighted_population
        features[f"population_grid_cells_{suffix}"] = grid_cells

    return features


def build_location_features(
    geocoded_path: Path = GEOCODED_RESTAURANTS,
) -> pd.DataFrame:
    """Build V2 location features for all geocoded restaurants."""
    restaurants = load_geocoded_restaurants(geocoded_path)
    con = duckdb.connect()

    rows = []
    try:
        for _, restaurant in restaurants.iterrows():
            rid = restaurant["restaurant_id"]
            name = restaurant["restaurant_name"]
            print(f"Processing {rid} — {name}")
            bbox = _restaurant_bbox_2154(restaurant.geometry)

            sirene = load_sirene_subset_bbox(bbox, con=con)
            print(f"  Sirene points in local bbox: {len(sirene):,}")
            carreaux = load_carreaux_subset_bbox(bbox, con=con)
            print(f"  Carreaux cells in local bbox: {len(carreaux):,}")

            rows.append(_features_for_restaurant(restaurant, sirene, carreaux))
    finally:
        con.close()

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def save_location_features(df: pd.DataFrame) -> Path:
    df.to_csv(FEATURES_OUTPUT, index=False)
    print(f"Wrote {FEATURES_OUTPUT}")
    return FEATURES_OUTPUT


def run_feature_generation() -> Path:
    df = build_location_features()
    return save_location_features(df)


if __name__ == "__main__":
    run_feature_generation()
