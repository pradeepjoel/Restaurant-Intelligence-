"""
Build BPE point-of-interest count features around restaurants.

BPE (Base Permanente des Equipements) gives typed public/service facilities
such as education, health, transport, sport/leisure/culture, tourism, commerce,
and services. Distances are calculated in EPSG:2154 so buffers are in meters.

Run:
    python bpe_features.py
"""

from __future__ import annotations

import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import polars as pl
from shapely import wkt
from shapely.geometry import shape

BASE_DIR = Path(__file__).resolve().parent
DATA_SOURCES_DIR = BASE_DIR / "data_sources"
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
BPE_SHP = DATA_SOURCES_DIR / "bpe23-nettoye.shp"
OUTPUT_CSV = BASE_DIR / "restaurant_bpe_features.csv"
REPORT_MD = BASE_DIR / "bpe_features_report.md"

EPSG_WGS84 = 4326
EPSG_FRANCE_LAMBERT93 = 2154
BUFFER_RADII_M = (500, 1000)
MAX_BUFFER_RADIUS_M = max(BUFFER_RADII_M)

BPE_COLUMNS = [
    "domaine",
    "sdom",
    "lib_sdom",
    "typequ",
    "lib_equ",
    "siret",
    "lambert_x",
    "lambert_y",
    "longitude",
    "latitude",
    "epsg",
]

CATEGORY_KEYWORDS = {
    "education": (
        "enseignement",
        "ecole",
        "college",
        "lycee",
        "formation",
    ),
    "health": (
        "sante",
        "medecin",
        "pharmacie",
        "hopital",
        "clinique",
    ),
    "transport": (
        "transport",
        "gare",
        "station",
        "arret",
    ),
    "sports_leisure_culture": (
        "sport",
        "loisir",
        "culture",
        "cinema",
        "bibliotheque",
        "theatre",
        "musee",
    ),
    "tourism": (
        "tourisme",
        "hotel",
        "camping",
    ),
    "commerce_services": (
        "commerce",
        "service",
    ),
}

CATEGORY_NAMES = list(CATEGORY_KEYWORDS)

DOMAIN_CATEGORY_MAP = {
    "A": "commerce_services",  # Services aux particuliers
    "B": "commerce_services",  # Commerces
    "C": "education",  # Enseignement
    "D": "health",  # Santé et action sociale
    "E": "transport",  # Transports et déplacements
    "F": "sports_leisure_culture",  # Sports, loisirs et culture
    "G": "tourism",  # Tourisme
}

FULL_FRANCE_BPE_PATTERNS = [
    "BPE24.parquet",
    "bpe24*.parquet",
    "bpe24*.csv",
    "bpe24*.geojson",
    "bpe_2024_geolocated_france.*",
    "equipements_geolocalises_2024*",
]

TABULAR_SOURCE_SUFFIXES = {".parquet", ".csv"}
GEOSPATIAL_SOURCE_SUFFIXES = {".geojson", ".json", ".shp"}

OUTPUT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "bpe_total_count_500m",
    "bpe_total_count_1000m",
    "bpe_education_count_500m",
    "bpe_education_count_1000m",
    "bpe_health_count_500m",
    "bpe_health_count_1000m",
    "bpe_transport_count_500m",
    "bpe_transport_count_1000m",
    "bpe_sports_leisure_culture_count_500m",
    "bpe_sports_leisure_culture_count_1000m",
    "bpe_tourism_count_500m",
    "bpe_tourism_count_1000m",
    "bpe_commerce_services_count_500m",
    "bpe_commerce_services_count_1000m",
]


def strip_accents(value: str) -> str:
    """Return lowercase ASCII text so accented and unaccented labels both match."""
    normalized = unicodedata.normalize("NFKD", value)
    return normalized.encode("ascii", "ignore").decode("ascii").lower()


def normalized_text(row: pd.Series) -> str:
    """Join the BPE text fields used for broad category matching."""
    parts = []
    for column in (
        "domaine",
        "lib_sdom",
        "lib_equ",
        "dom",
        "sdom",
        "typequ",
        "nomrs",
        "cnomrs",
    ):
        value = row.get(column)
        if pd.notna(value):
            parts.append(str(value))
    return strip_accents(" ".join(parts))


def category_flags_from_text(text: str) -> dict[str, bool]:
    """Classify one BPE row with simple, readable keyword rules."""
    return {
        category: any(keyword in text for keyword in keywords)
        for category, keywords in CATEGORY_KEYWORDS.items()
    }


def detect_bpe_source() -> Path:
    """Prefer a full-France BPE 2024 source; fall back to the old shapefile."""
    for pattern in FULL_FRANCE_BPE_PATTERNS:
        for candidate in sorted(DATA_SOURCES_DIR.glob(pattern)):
            if candidate.is_file():
                return candidate

    if BPE_SHP.exists():
        return BPE_SHP

    raise FileNotFoundError(
        "No BPE source found. Expected a full-France BPE file such as "
        "data_sources/BPE24.parquet or the fallback data_sources/bpe23-nettoye.shp."
    )


def _buffered_bounds(restaurants: gpd.GeoDataFrame, target_crs: int) -> tuple[float, float, float, float]:
    """Bounds around all restaurants with a 1000m safety buffer."""
    buffered = gpd.GeoSeries(
        restaurants.geometry.buffer(MAX_BUFFER_RADIUS_M),
        crs=restaurants.crs,
    ).to_crs(target_crs)
    minx, miny, maxx, maxy = buffered.total_bounds
    return float(minx), float(miny), float(maxx), float(maxy)


def _buffered_bounds_by_restaurant(
    restaurants: gpd.GeoDataFrame,
    target_crs: int,
) -> list[tuple[float, float, float, float]]:
    """One buffered bbox per restaurant, avoiding a huge cross-France rectangle."""
    buffered = gpd.GeoSeries(
        restaurants.geometry.buffer(MAX_BUFFER_RADIUS_M),
        crs=restaurants.crs,
    ).to_crs(target_crs)
    return [tuple(float(value) for value in geom.bounds) for geom in buffered]


def _or_bbox_filter(
    x_column: str,
    y_column: str,
    boxes: list[tuple[float, float, float, float]],
) -> pl.Expr:
    filters = [
        pl.col(x_column).is_between(minx, maxx) & pl.col(y_column).is_between(miny, maxy)
        for minx, miny, maxx, maxy in boxes
    ]
    if not filters:
        return pl.lit(True)
    combined = filters[0]
    for expr in filters[1:]:
        combined = combined | expr
    return combined


def _source_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in TABULAR_SOURCE_SUFFIXES:
        return "tabular"
    if suffix in GEOSPATIAL_SOURCE_SUFFIXES:
        return "geospatial"
    raise ValueError(f"Unsupported BPE source format: {path}")


def _first_existing_column(schema_names: list[str], candidates: list[str]) -> str | None:
    lookup = {name.lower(): name for name in schema_names}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def _tabular_select_expressions(schema_names: list[str]) -> list[pl.Expr]:
    """Project only useful columns and normalize source-specific casing."""
    lookup = {name.lower(): name for name in schema_names}
    canonical_groups = {
        "dom": ["dom"],
        "domaine": ["domaine"],
        "sdom": ["sdom"],
        "lib_sdom": ["lib_sdom"],
        "typequ": ["typequ"],
        "lib_equ": ["lib_equ"],
        "siret": ["siret"],
        "nomrs": ["nomrs", "name", "nom"],
        "cnomrs": ["cnomrs"],
        "libcom": ["libcom", "city", "commune"],
        "codpos": ["codpos", "postal_code", "code_postal"],
        "longitude": ["longitude", "lon", "lng", "x"],
        "latitude": ["latitude", "lat", "y"],
        "lambert_x": ["lambert_x", "x_l93", "x_lambert", "xcoord"],
        "lambert_y": ["lambert_y", "y_l93", "y_lambert", "ycoord"],
        "epsg": ["epsg", "srid"],
        "geometry": ["geometry", "geom", "wkt"],
    }

    expressions: list[pl.Expr] = []
    used_originals: set[str] = set()
    for output_name, candidates in canonical_groups.items():
        original = None
        for candidate in candidates:
            original = lookup.get(candidate.lower())
            if original is not None:
                break
        if original is None or original in used_originals:
            continue
        used_originals.add(original)
        expressions.append(pl.col(original).alias(output_name))
    return expressions


def _parse_geometry(value: Any) -> Any:
    """Parse WKT or GeoJSON-like geometry values when a source has geometry text."""
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "geom_type"):
        return value
    if isinstance(value, dict):
        try:
            return shape(value)
        except Exception:
            return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return wkt.loads(text)
    except Exception:
        return None


def load_restaurants_2154(path: Path = GEOCODED_RESTAURANTS) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run geocode_restaurants.py first.")

    df = pd.read_csv(path)
    required = {"restaurant_id", "restaurant_name", "latitude", "longitude"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path.name} missing columns: {missing}")

    geometry = gpd.points_from_xy(df["longitude"], df["latitude"], crs=EPSG_WGS84)
    restaurants = gpd.GeoDataFrame(df, geometry=geometry, crs=EPSG_WGS84)
    return restaurants.to_crs(EPSG_FRANCE_LAMBERT93)


def load_bpe_2154(
    path: Path | None = None,
    restaurants: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    """Load nearby BPE points and project them to EPSG:2154.

    Full-France BPE files can contain millions of rows, so we bbox-filter near
    the restaurants before converting to GeoPandas.
    """
    source_path = path or detect_bpe_source()
    if not source_path.exists():
        raise FileNotFoundError(f"{source_path} not found.")

    kind = _source_kind(source_path)
    if kind == "tabular":
        bpe = _load_tabular_bpe_2154(source_path, restaurants)
    else:
        bpe = _load_geospatial_bpe_2154(source_path, restaurants)

    return add_bpe_categories(bpe)


def _load_tabular_bpe_2154(
    path: Path,
    restaurants: gpd.GeoDataFrame | None,
) -> gpd.GeoDataFrame:
    if path.suffix.lower() == ".parquet":
        lazy = pl.scan_parquet(path)
    else:
        lazy = pl.scan_csv(path, infer_schema_length=5000, ignore_errors=True)

    schema = lazy.collect_schema()
    schema_names = schema.names()
    expressions = _tabular_select_expressions(schema_names)
    if not expressions:
        raise ValueError(f"{path.name} has no usable BPE columns.")

    selected = lazy.select(expressions)
    source_row_count = lazy.select(pl.len()).collect().item()

    coordinate_system = "unknown"
    if {"longitude", "latitude"}.issubset(set(selected.collect_schema().names())):
        coordinate_system = "EPSG:4326 longitude/latitude"
        selected = selected.with_columns(
            pl.col("longitude").cast(pl.Float64, strict=False),
            pl.col("latitude").cast(pl.Float64, strict=False),
        )
        if restaurants is not None:
            selected = selected.filter(
                _or_bbox_filter(
                    "longitude",
                    "latitude",
                    _buffered_bounds_by_restaurant(restaurants, EPSG_WGS84),
                )
            )
    elif {"lambert_x", "lambert_y"}.issubset(set(selected.collect_schema().names())):
        coordinate_system = "EPSG:2154 Lambert-93 coordinates"
        selected = selected.with_columns(
            pl.col("lambert_x").cast(pl.Float64, strict=False),
            pl.col("lambert_y").cast(pl.Float64, strict=False),
        )
        if restaurants is not None:
            selected = selected.filter(
                _or_bbox_filter(
                    "lambert_x",
                    "lambert_y",
                    _buffered_bounds_by_restaurant(restaurants, EPSG_FRANCE_LAMBERT93),
                )
            )

    nearby_df = selected.collect().to_pandas()
    nearby_df = _ensure_bpe_columns(nearby_df)
    gdf = _dataframe_to_bpe_gdf(nearby_df)
    gdf.attrs["source_info"] = {
        "source_path": str(path.relative_to(BASE_DIR)),
        "source_kind": "tabular",
        "source_row_count": int(source_row_count),
        "nearby_rows_loaded": int(len(gdf)),
        "source_crs": coordinate_system,
    }
    return gdf


def _load_geospatial_bpe_2154(
    path: Path,
    restaurants: gpd.GeoDataFrame | None,
) -> gpd.GeoDataFrame:
    read_kwargs: dict[str, Any] = {}
    if path.suffix.lower() == ".shp":
        read_kwargs["columns"] = BPE_COLUMNS
    if restaurants is not None:
        read_kwargs["bbox"] = _buffered_bounds(restaurants, EPSG_WGS84)

    bpe = gpd.read_file(path, **read_kwargs)
    source_row_count = len(bpe)
    if bpe.crs is None:
        bpe = bpe.set_crs(EPSG_WGS84)
    source_crs = str(bpe.crs)
    bpe = bpe[~bpe.geometry.isna()].copy()
    bpe.columns = [column.lower() for column in bpe.columns]
    bpe = _ensure_bpe_columns(bpe)
    bpe = bpe.to_crs(EPSG_FRANCE_LAMBERT93)
    bpe.attrs["source_info"] = {
        "source_path": str(path.relative_to(BASE_DIR)),
        "source_kind": "geospatial",
        "source_row_count": int(source_row_count),
        "nearby_rows_loaded": int(len(bpe)),
        "source_crs": source_crs,
    }
    return bpe


def _ensure_bpe_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [column.lower() for column in df.columns]
    for column in (
        "dom",
        "domaine",
        "sdom",
        "lib_sdom",
        "typequ",
        "lib_equ",
        "nomrs",
        "cnomrs",
        "siret",
        "longitude",
        "latitude",
        "lambert_x",
        "lambert_y",
        "epsg",
    ):
        if column not in df.columns:
            df[column] = pd.NA
    return df


def _dataframe_to_bpe_gdf(df: pd.DataFrame) -> gpd.GeoDataFrame:
    if df.empty:
        return gpd.GeoDataFrame(df, geometry=[], crs=EPSG_FRANCE_LAMBERT93)

    if "geometry" in df.columns and df["geometry"].notna().any():
        geometry = df["geometry"].apply(_parse_geometry)
        gdf = gpd.GeoDataFrame(df.drop(columns=["geometry"]), geometry=geometry, crs=EPSG_WGS84)
        gdf = gdf[~gdf.geometry.isna()].copy()
        return gdf.to_crs(EPSG_FRANCE_LAMBERT93)

    lon = pd.to_numeric(df.get("longitude"), errors="coerce")
    lat = pd.to_numeric(df.get("latitude"), errors="coerce")
    if lon.notna().any() and lat.notna().any():
        valid = df[lon.notna() & lat.notna()].copy()
        geometry = gpd.points_from_xy(
            pd.to_numeric(valid["longitude"], errors="coerce"),
            pd.to_numeric(valid["latitude"], errors="coerce"),
            crs=EPSG_WGS84,
        )
        return gpd.GeoDataFrame(valid, geometry=geometry, crs=EPSG_WGS84).to_crs(
            EPSG_FRANCE_LAMBERT93
        )

    x = pd.to_numeric(df.get("lambert_x"), errors="coerce")
    y = pd.to_numeric(df.get("lambert_y"), errors="coerce")
    if x.notna().any() and y.notna().any():
        valid = df[x.notna() & y.notna()].copy()
        geometry = gpd.points_from_xy(
            pd.to_numeric(valid["lambert_x"], errors="coerce"),
            pd.to_numeric(valid["lambert_y"], errors="coerce"),
            crs=EPSG_FRANCE_LAMBERT93,
        )
        return gpd.GeoDataFrame(valid, geometry=geometry, crs=EPSG_FRANCE_LAMBERT93)

    raise ValueError("BPE source has no usable geometry, longitude/latitude, or Lambert coordinates.")


def add_bpe_categories(bpe: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add one boolean flag per broad BPE category."""
    source_attrs = bpe.attrs.copy()
    bpe = bpe.copy()
    bpe.attrs.update(source_attrs)
    texts = bpe.apply(normalized_text, axis=1)
    for category in CATEGORY_NAMES:
        keywords = CATEGORY_KEYWORDS[category]
        text_match = texts.apply(
            lambda text, kws=keywords: any(keyword in text for keyword in kws)
        )
        bpe[f"category_{category}"] = text_match

    if "dom" in bpe.columns:
        dom_codes = bpe["dom"].fillna("").astype(str).str.strip().str[:1].str.upper()
        for dom_code, category in DOMAIN_CATEGORY_MAP.items():
            bpe.loc[dom_codes == dom_code, f"category_{category}"] = True
    return bpe


def build_bpe_features(
    restaurants: gpd.GeoDataFrame,
    bpe: gpd.GeoDataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for _, restaurant in restaurants.iterrows():
        row: dict[str, Any] = {
            "restaurant_id": restaurant["restaurant_id"],
            "restaurant_name": restaurant["restaurant_name"],
        }

        for radius_m in BUFFER_RADII_M:
            buffer_geom = restaurant.geometry.buffer(radius_m)
            local_bpe = bpe[bpe.within(buffer_geom)]
            row[f"bpe_total_count_{radius_m}m"] = int(len(local_bpe))

            for category in CATEGORY_NAMES:
                column = f"category_{category}"
                row[f"bpe_{category}_count_{radius_m}m"] = int(
                    local_bpe[column].sum()
                )

        rows.append(row)

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def build_report(
    restaurants: gpd.GeoDataFrame,
    bpe: gpd.GeoDataFrame,
    features: pd.DataFrame,
) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    source_info = bpe.attrs.get("source_info", {})
    category_totals = {
        category: int(bpe[f"category_{category}"].sum())
        for category in CATEGORY_NAMES
    }

    sections = [
        "# BPE features report",
        "",
        f"Generated by `bpe_features.py` at {generated}.",
        "",
        f"**Restaurants processed:** {len(restaurants):,}",
        f"**BPE source:** `{source_info.get('source_path', 'unknown')}`",
        f"**BPE source row count:** {source_info.get('source_row_count', len(bpe)):,}",
        f"**Nearby BPE point rows loaded:** {len(bpe):,}",
        f"**BPE CRS / coordinates:** {source_info.get('source_crs', 'unknown')}",
        f"**Output:** `{OUTPUT_CSV.name}`",
        "",
        "## What BPE adds compared to SIRENE",
        "",
        "SIRENE is excellent for establishment density and business activity codes. "
        "BPE adds a curated facilities layer: schools, health facilities, transport "
        "points, sports/leisure/culture facilities, tourism, commerce, and services. "
        "That makes it better for describing the surrounding environment than raw "
        "business counts alone.",
        "",
        "## Why EPSG:2154 is required",
        "",
        "Restaurant and BPE coordinates start in latitude/longitude (EPSG:4326), where "
        "one degree is not one meter. The scripts reproject both layers to EPSG:2154 "
        "before creating 500m and 1000m buffers, so distance calculations are in meters.",
        "",
        "## Category mapping",
        "",
        "Categories are matched first from BPE domain codes when available "
        "(`A/B` commerce-services, `C` education, `D` health, `E` transport, "
        "`F` sports/leisure/culture, `G` tourism), then with robust text rules "
        "on lowercased, accent-stripped labels.",
        "",
        "| Category | Keywords | BPE rows matched in nearby loaded subset |",
        "|----------|----------|-------------------------------:|",
    ]

    for category, keywords in CATEGORY_KEYWORDS.items():
        sections.append(
            f"| `{category}` | {', '.join(f'`{kw}`' for kw in keywords)} | "
            f"{category_totals[category]:,} |"
        )

    sections.extend(
        [
            "",
            "## Per-restaurant BPE counts",
            "",
            _format_table(features),
            "",
            "## Coverage notes",
            "",
            _format_coverage_notes(features),
            "",
            "## Limitations",
            "",
            "- Text matching is intentionally simple and explainable, but labels can vary.",
            "- A BPE point can match more than one broad category if its labels contain "
            "multiple keywords.",
            "- BPE is a curated facilities dataset, not a full replacement for OSM, GTFS, "
            "or business registry data.",
            "",
            "## Next steps",
            "",
            "- OpenStreetMap for visible POIs and richer storefront/amenity tags",
            "- GTFS for transit stop, route, and frequency features",
            "- Events data for temporary demand drivers",
            "- Weather and vacation-calendar dynamic joins",
            "",
        ]
    )
    return "\n".join(sections)


def _format_coverage_notes(features: pd.DataFrame) -> str:
    zero_coverage = features[features["bpe_total_count_1000m"] == 0]
    if zero_coverage.empty:
        return "_Every restaurant has at least one BPE point within 1000m._"

    lines = [
        "The following restaurants have no BPE points within 1000m in the current "
        "BPE source. This can happen when the source has sparse coverage near "
        "the restaurant sample or the source file is not full-France:"
    ]
    for _, row in zero_coverage.iterrows():
        lines.append(f"- `{row['restaurant_id']}` {row['restaurant_name']}")
    return "\n".join(lines)


def _format_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    header = "| " + " | ".join(df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = [
        "| " + " | ".join(str(row[col]) for col in df.columns) + " |"
        for _, row in df.iterrows()
    ]
    return "\n".join([header, sep, *body])


def run() -> tuple[Path, Path]:
    restaurants = load_restaurants_2154()
    bpe = load_bpe_2154(restaurants=restaurants)
    source_info = bpe.attrs.get("source_info", {})
    print(f"Restaurants loaded: {len(restaurants):,}")
    print(f"BPE source: {source_info.get('source_path', 'unknown')}")
    print(f"BPE source rows: {source_info.get('source_row_count', len(bpe)):,}")
    print(f"BPE CRS / coordinates: {source_info.get('source_crs', 'unknown')}")
    print(f"Nearby BPE point rows loaded: {len(bpe):,}")

    features = build_bpe_features(restaurants, bpe)
    features.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {OUTPUT_CSV}")

    report = build_report(restaurants, bpe, features)
    REPORT_MD.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_MD}")
    return OUTPUT_CSV, REPORT_MD


if __name__ == "__main__":
    run()
