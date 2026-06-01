"""
Build nearest BPE distance features around restaurants.

Distances are measured in EPSG:2154, so output values are meters.

Run:
    python bpe_distance_features.py
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from bpe_features import (
    CATEGORY_NAMES,
    GEOCODED_RESTAURANTS,
    load_bpe_2154,
    load_restaurants_2154,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_CSV = BASE_DIR / "restaurant_bpe_distance_features.csv"
MAX_NEAREST_DISTANCE_M = 1000

OUTPUT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "nearest_bpe_education_distance_m",
    "nearest_bpe_health_distance_m",
    "nearest_bpe_transport_distance_m",
    "nearest_bpe_sports_leisure_culture_distance_m",
    "nearest_bpe_tourism_distance_m",
    "nearest_bpe_commerce_services_distance_m",
]


def _nearest_distances(
    restaurants: gpd.GeoDataFrame,
    category_bpe: gpd.GeoDataFrame,
    distance_column: str,
) -> pd.Series:
    """Return one nearest distance per restaurant for one BPE category."""
    if category_bpe.empty:
        return pd.Series([pd.NA] * len(restaurants), index=restaurants.index)

    # sjoin_nearest uses the projected CRS units. Here that is EPSG:2154 meters.
    # We cap the search at 1000m so a restaurant outside the BPE coverage area
    # gets null distances instead of a misleading far-away facility.
    joined = gpd.sjoin_nearest(
        restaurants[["restaurant_id", "geometry"]],
        category_bpe[["geometry"]],
        how="left",
        distance_col=distance_column,
        max_distance=MAX_NEAREST_DISTANCE_M,
    )
    return joined.groupby(joined.index)[distance_column].min()


def build_bpe_distance_features(
    restaurants: gpd.GeoDataFrame,
    bpe: gpd.GeoDataFrame,
) -> pd.DataFrame:
    rows = pd.DataFrame(
        {
            "restaurant_id": restaurants["restaurant_id"].values,
            "restaurant_name": restaurants["restaurant_name"].values,
        },
        index=restaurants.index,
    )

    for category in CATEGORY_NAMES:
        output_column = f"nearest_bpe_{category}_distance_m"
        category_bpe = bpe[bpe[f"category_{category}"]]
        distances = _nearest_distances(restaurants, category_bpe, output_column)
        rows[output_column] = distances.reindex(restaurants.index).round(2)

    return rows.reset_index(drop=True)[OUTPUT_COLUMNS]


def run() -> Path:
    restaurants = load_restaurants_2154(GEOCODED_RESTAURANTS)
    bpe = load_bpe_2154(restaurants=restaurants)
    source_info = bpe.attrs.get("source_info", {})
    print(f"Restaurants loaded: {len(restaurants):,}")
    print(f"BPE source: {source_info.get('source_path', 'unknown')}")
    print(f"BPE source rows: {source_info.get('source_row_count', len(bpe)):,}")
    print(f"BPE CRS / coordinates: {source_info.get('source_crs', 'unknown')}")
    print(f"Nearby BPE point rows loaded: {len(bpe):,}")

    features = build_bpe_distance_features(restaurants, bpe)
    features.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {OUTPUT_CSV}")
    return OUTPUT_CSV


if __name__ == "__main__":
    run()
