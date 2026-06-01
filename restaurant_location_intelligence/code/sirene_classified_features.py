"""
Build business-classified SIRENE environment features around restaurants.

This script is intentionally separate from location_features.py. It adds a
semantic layer by joining the SIRENE geolocation parquet to StockEtablissement
on `siret`, then classifying active establishments by NAF/APE code.

Memory safety:
- Polars LazyFrame scans project only needed columns.
- Geolocation is bbox-filtered around each restaurant before collection.
- StockEtablissement is scanned once for the nearby SIRETs only.
- GeoPandas/Shapely are used only after the local subset is small.

Run:
    python sirene_classified_features.py
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import polars as pl
from pyproj import Transformer

BASE_DIR = Path(__file__).resolve().parent
GEOCODED_RESTAURANTS = BASE_DIR / "geocoded_restaurants.csv"
SIRENE_GEO_PARQUET = BASE_DIR / "GeolocalisationEtablissement_Sirene_pour_etudes_statistiques_utf8.parquet"
STOCK_ETABLISSEMENT_PARQUET = BASE_DIR / "StockEtablissement.parquet"
FEATURES_OUTPUT = BASE_DIR / "restaurant_classified_location_features.csv"
REPORT_OUTPUT = BASE_DIR / "sirene_classified_features_report.md"

EPSG_WGS84 = 4326
EPSG_FRANCE_LAMBERT93 = 2154
BUFFER_RADIUS_M = 500

STOCK_COLUMNS = [
    "siret",
    "etatAdministratifEtablissement",
    "activitePrincipaleEtablissement",
    "trancheEffectifsEtablissement",
    "activitePrincipaleNAF25Etablissement",
]

FEATURE_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "latitude",
    "longitude",
    "active_establishment_count_500m",
    "competitor_restaurant_count_500m",
    "restaurant_traditional_count_500m",
    "restaurant_fast_food_count_500m",
    "cafeteria_count_500m",
    "bar_drinks_count_500m",
    "bakery_count_500m",
    "food_retail_count_500m",
    "retail_count_500m",
    "office_services_count_500m",
    "hotel_tourism_count_500m",
    "education_proxy_count_500m",
]

CATEGORY_COLUMNS = [
    "restaurant_traditional_count_500m",
    "restaurant_fast_food_count_500m",
    "cafeteria_count_500m",
    "bar_drinks_count_500m",
    "bakery_count_500m",
    "food_retail_count_500m",
    "retail_count_500m",
    "office_services_count_500m",
    "hotel_tourism_count_500m",
    "education_proxy_count_500m",
]

WARNING_THRESHOLDS = {
    "active_establishment_count_500m": 20_000,
    "competitor_restaurant_count_500m": 500,
    "restaurant_traditional_count_500m": 300,
    "restaurant_fast_food_count_500m": 250,
    "retail_count_500m": 3_000,
    "office_services_count_500m": 5_000,
    "education_proxy_count_500m": 300,
}


def _check_inputs() -> None:
    missing = [
        path
        for path in (
            GEOCODED_RESTAURANTS,
            SIRENE_GEO_PARQUET,
            STOCK_ETABLISSEMENT_PARQUET,
        )
        if not path.exists()
    ]
    if missing:
        paths = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(f"Missing required input file(s):\n{paths}")


def _load_restaurants() -> pl.DataFrame:
    restaurants = pl.read_csv(GEOCODED_RESTAURANTS)
    required = {"restaurant_id", "restaurant_name", "latitude", "longitude"}
    missing = sorted(required - set(restaurants.columns))
    if missing:
        raise ValueError(f"{GEOCODED_RESTAURANTS.name} missing columns: {missing}")

    transformer = Transformer.from_crs(
        EPSG_WGS84, EPSG_FRANCE_LAMBERT93, always_xy=True
    )
    xs, ys = transformer.transform(
        restaurants["longitude"].to_list(),
        restaurants["latitude"].to_list(),
    )
    return restaurants.with_columns(
        pl.Series("x_2154", xs),
        pl.Series("y_2154", ys),
    )


def _nearby_geolocation_candidates(restaurants: pl.DataFrame) -> pl.DataFrame:
    """
    Bbox-filter geolocation rows around each restaurant using Polars lazy scans.

    The resulting frame may include points in the square around each restaurant;
    exact circle filtering happens later after the stock join.
    """
    frames: list[pl.DataFrame] = []

    for row in restaurants.iter_rows(named=True):
        x = float(row["x_2154"])
        y = float(row["y_2154"])
        minx = x - BUFFER_RADIUS_M
        maxx = x + BUFFER_RADIUS_M
        miny = y - BUFFER_RADIUS_M
        maxy = y + BUFFER_RADIUS_M

        local = (
            pl.scan_parquet(SIRENE_GEO_PARQUET)
            .select(["siret", "x", "y", "epsg"])
            .filter(
                (pl.col("epsg") == str(EPSG_FRANCE_LAMBERT93))
                & (pl.col("x").is_not_null())
                & (pl.col("y").is_not_null())
                & (pl.col("x") >= minx)
                & (pl.col("x") <= maxx)
                & (pl.col("y") >= miny)
                & (pl.col("y") <= maxy)
            )
            .with_columns(
                pl.lit(row["restaurant_id"]).alias("restaurant_id"),
                pl.lit(row["restaurant_name"]).alias("restaurant_name"),
                pl.lit(row["latitude"]).alias("latitude"),
                pl.lit(row["longitude"]).alias("longitude"),
                pl.lit(x).alias("restaurant_x_2154"),
                pl.lit(y).alias("restaurant_y_2154"),
            )
            .collect()
        )
        print(
            f"{row['restaurant_id']} {row['restaurant_name']}: "
            f"{local.height:,} geolocation rows in 500m bbox"
        )
        frames.append(local)

    if not frames:
        return pl.DataFrame()

    return pl.concat(frames, how="vertical")


def _active_stock_for_sirets(sirets: list[str]) -> pl.LazyFrame:
    return (
        pl.scan_parquet(STOCK_ETABLISSEMENT_PARQUET)
        .select(STOCK_COLUMNS)
        .filter(
            (pl.col("siret").is_in(sirets))
            & (pl.col("etatAdministratifEtablissement") == "A")
        )
    )


def _joined_active_candidates(candidates: pl.DataFrame) -> pl.DataFrame:
    if candidates.is_empty():
        return pl.DataFrame()

    nearby_sirets = candidates.select("siret").unique().to_series().to_list()
    print(f"Unique nearby SIRETs before stock join: {len(nearby_sirets):,}")

    joined = (
        candidates.lazy()
        .join(_active_stock_for_sirets(nearby_sirets), on="siret", how="inner")
        .collect()
    )
    print(f"Nearby active establishments after stock join: {joined.height:,}")
    return joined


def _normalize_ape(code: Any) -> str:
    if code is None or pd.isna(code):
        return ""
    return str(code).strip().upper()


def _category_flags(ape_code: Any) -> dict[str, bool]:
    code = _normalize_ape(ape_code)
    return {
        "restaurant_traditional": code == "56.10A",
        "restaurant_fast_food": code == "56.10C",
        "cafeteria": code == "56.10B",
        "bar_drinks": code == "56.30Z",
        "bakery": code == "10.71C",
        "food_retail": code.startswith("47.2"),
        "retail": code.startswith("47"),
        "office_services": code.startswith(
            ("62", "64", "66", "69", "70", "71", "73", "82")
        ),
        "hotel_tourism": code.startswith("55"),
        "education_proxy": code.startswith("85"),
    }


def _empty_feature_row(row: dict[str, Any]) -> dict[str, Any]:
    feature = {
        "restaurant_id": row["restaurant_id"],
        "restaurant_name": row["restaurant_name"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
        "active_establishment_count_500m": 0,
        "competitor_restaurant_count_500m": 0,
    }
    for col in CATEGORY_COLUMNS:
        feature[col] = 0
    return feature


def _classified_counts(restaurants: pl.DataFrame, joined: pl.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    if joined.is_empty():
        for restaurant in restaurants.iter_rows(named=True):
            rows.append(_empty_feature_row(restaurant))
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

    pdf = joined.to_pandas()
    points = gpd.points_from_xy(pdf["x"], pdf["y"], crs=EPSG_FRANCE_LAMBERT93)
    gdf = gpd.GeoDataFrame(pdf, geometry=points, crs=EPSG_FRANCE_LAMBERT93)

    for restaurant in restaurants.iter_rows(named=True):
        feature = _empty_feature_row(restaurant)
        rid = restaurant["restaurant_id"]
        site_candidates = gdf[gdf["restaurant_id"] == rid]

        if not site_candidates.empty:
            buffer_geom = gpd.GeoSeries(
                gpd.points_from_xy(
                    [restaurant["x_2154"]],
                    [restaurant["y_2154"]],
                    crs=EPSG_FRANCE_LAMBERT93,
                )
            ).iloc[0].buffer(BUFFER_RADIUS_M)
            inside = site_candidates[site_candidates.within(buffer_geom)]
            feature["active_establishment_count_500m"] = int(len(inside))

            category_totals = {col: 0 for col in CATEGORY_COLUMNS}
            for ape_code in inside["activitePrincipaleEtablissement"]:
                flags = _category_flags(ape_code)
                for category, present in flags.items():
                    if present:
                        category_totals[f"{category}_count_500m"] += 1

            for col, value in category_totals.items():
                feature[col] = int(value)

            feature["competitor_restaurant_count_500m"] = int(
                feature["restaurant_traditional_count_500m"]
                + feature["restaurant_fast_food_count_500m"]
                + feature["cafeteria_count_500m"]
            )

        rows.append(feature)

    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def _find_warnings(features: pd.DataFrame) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for _, row in features.iterrows():
        for column, threshold in WARNING_THRESHOLDS.items():
            value = int(row[column])
            if value > threshold:
                warnings.append(
                    {
                        "restaurant_id": row["restaurant_id"],
                        "restaurant_name": row["restaurant_name"],
                        "metric": column,
                        "value": value,
                        "threshold": threshold,
                    }
                )
    return warnings


def _format_table(df: pd.DataFrame, columns: list[str] | None = None) -> str:
    if df.empty:
        return "_No rows._"
    subset = df[columns] if columns else df
    header = "| " + " | ".join(subset.columns) + " |"
    sep = "| " + " | ".join("---" for _ in subset.columns) + " |"
    body = [
        "| " + " | ".join(str(row[col]) for col in subset.columns) + " |"
        for _, row in subset.iterrows()
    ]
    return "\n".join([header, sep, *body])


def build_report(features: pd.DataFrame, warnings: list[dict[str, Any]]) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    count_cols = [
        "restaurant_id",
        "restaurant_name",
        "active_establishment_count_500m",
        "competitor_restaurant_count_500m",
        *CATEGORY_COLUMNS,
    ]

    sections = [
        "# SIRENE classified features report",
        "",
        f"Generated by `sirene_classified_features.py` at {generated}.",
        "",
        f"**Restaurants processed:** {len(features):,}",
        f"**Output:** `{FEATURES_OUTPUT.name}`",
        "",
        "## Why this layer is better than raw density",
        "",
        "Raw SIRENE geolocation density counts every nearby establishment point. This "
        "classified layer joins those points to `StockEtablissement.parquet` by `siret`, "
        "keeps only active establishments, and uses `activitePrincipaleEtablissement` "
        "NAF/APE codes to separate restaurants, bars, bakeries, retail, offices, hotels, "
        "and education proxies.",
        "",
        "## Per-restaurant category counts",
        "",
        _format_table(features, count_cols),
        "",
        "## Warnings",
        "",
    ]

    if warnings:
        warning_df = pd.DataFrame(warnings)
        sections.append(_format_table(warning_df))
    else:
        sections.append("_No unusual category counts triggered the heuristic thresholds._")

    sections.extend(
        [
            "",
            "## Category mapping",
            "",
            "| Category | NAF/APE rule |",
            "|----------|--------------|",
            "| restaurant_traditional | `56.10A` |",
            "| restaurant_fast_food | `56.10C` |",
            "| cafeteria | `56.10B` |",
            "| bar_drinks | `56.30Z` |",
            "| bakery | `10.71C` |",
            "| food_retail | starts with `47.2` |",
            "| retail | starts with `47` |",
            "| office_services | starts with `62`, `64`, `66`, `69`, `70`, `71`, `73`, `82` |",
            "| hotel_tourism | starts with `55` |",
            "| education_proxy | starts with `85` |",
            "",
            "## Assumptions",
            "",
            "- `competitor_restaurant_count_500m` is the sum of traditional restaurants, "
            "fast-food restaurants, and cafeterias. Bars are counted separately.",
            "- Food retail is also a subset of all retail, so those two counts can overlap.",
            "- Target restaurants are not excluded from the counts because "
            "`geocoded_restaurants.csv` does not include their SIRET identifiers.",
            "- NAF/APE codes are useful proxies, but they are administrative activity "
            "codes, not a perfect storefront taxonomy.",
            "",
        ]
    )
    return "\n".join(sections)


def build_classified_features() -> pd.DataFrame:
    _check_inputs()
    restaurants = _load_restaurants()
    print(f"Restaurants loaded: {restaurants.height:,}")

    candidates = _nearby_geolocation_candidates(restaurants)
    print(f"Total geolocation bbox candidates: {candidates.height:,}")

    joined = _joined_active_candidates(candidates)
    features = _classified_counts(restaurants, joined)
    return features


def run() -> tuple[Path, Path]:
    features = build_classified_features()
    features.to_csv(FEATURES_OUTPUT, index=False)
    print(f"Wrote {FEATURES_OUTPUT}")

    warnings = _find_warnings(features)
    report = build_report(features, warnings)
    REPORT_OUTPUT.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_OUTPUT}")
    return FEATURES_OUTPUT, REPORT_OUTPUT


if __name__ == "__main__":
    run()
