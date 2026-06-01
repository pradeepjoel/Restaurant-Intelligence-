"""
Geocode restaurant addresses via the French BAN API.

Expected input: restaurants.csv with columns:
  restaurant_id, restaurant_name, address, city, postal_code

Output: geocoded_restaurants.csv
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RESTAURANTS_CSV = BASE_DIR / "restaurants.csv"
TEMPLATE_CSV = BASE_DIR / "restaurants_template.csv"
OUTPUT_CSV = BASE_DIR / "geocoded_restaurants.csv"

BAN_SEARCH_URL = "https://api-adresse.data.gouv.fr/search/"

REQUIRED_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "address",
    "city",
    "postal_code",
]

OUTPUT_COLUMNS = [
    "restaurant_id",
    "restaurant_name",
    "address",
    "city",
    "postal_code",
    "latitude",
    "longitude",
    "geocode_score",
    "geocode_label",
    "geocode_source",
]

TEMPLATE_ROWS = [
    {
        "restaurant_id": "R001",
        "restaurant_name": "Example Bistro",
        "address": "10 Rue de la Paix",
        "city": "Paris",
        "postal_code": "75002",
    },
    {
        "restaurant_id": "R002",
        "restaurant_name": "Example Brasserie",
        "address": "5 Place Bellecour",
        "city": "Lyon",
        "postal_code": "69002",
    },
]


def ensure_restaurants_template() -> Path:
    """Create restaurants_template.csv if restaurants.csv is missing."""
    if RESTAURANTS_CSV.exists():
        return RESTAURANTS_CSV

    df = pd.DataFrame(TEMPLATE_ROWS)
    df.to_csv(TEMPLATE_CSV, index=False)
    print(f"restaurants.csv not found.")
    print(f"Created template: {TEMPLATE_CSV}")
    print("Copy it to restaurants.csv, add your restaurants, then run geocoding again.")
    return TEMPLATE_CSV


def load_restaurants(path: Path | None = None) -> pd.DataFrame | None:
    """Load restaurants.csv; return None if only the template exists."""
    if not RESTAURANTS_CSV.exists():
        ensure_restaurants_template()
        return None

    input_path = path or RESTAURANTS_CSV
    df = pd.read_csv(input_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {input_path}: {missing}")
    return df


def geocode_address_ban(
    address: str,
    city: str,
    postal_code: str,
) -> dict[str, object]:
    """
    Geocode one address using the BAN search API.

    https://api-adresse.data.gouv.fr/search/
    """
    query = f"{address} {postal_code} {city}".strip()
    params = urllib.parse.urlencode({"q": query, "limit": 1})
    url = f"{BAN_SEARCH_URL}?{params}"

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "restaurant-location-intelligence/1.0"},
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        payload = json.loads(response.read().decode("utf-8"))

    features = payload.get("features") or []
    if not features:
        return {
            "latitude": None,
            "longitude": None,
            "geocode_score": None,
            "geocode_label": None,
            "geocode_source": "ban",
        }

    feature = features[0]
    lon, lat = feature["geometry"]["coordinates"]
    props = feature.get("properties") or {}
    return {
        "latitude": lat,
        "longitude": lon,
        "geocode_score": props.get("score"),
        "geocode_label": props.get("label"),
        "geocode_source": "ban",
    }


def geocode_restaurants(df: pd.DataFrame, pause_s: float = 0.2) -> pd.DataFrame:
    """Geocode each row; small pause between calls to be polite to the public API."""
    records = []
    for _, row in df.iterrows():
        geo = geocode_address_ban(
            str(row["address"]),
            str(row["city"]),
            str(row["postal_code"]),
        )
        records.append({**row.to_dict(), **geo})
        time.sleep(pause_s)
    return pd.DataFrame(records)


def run_geocoding() -> Path | None:
    """Geocode restaurants.csv and write geocoded_restaurants.csv."""
    df = load_restaurants()
    if df is None:
        return None

    print(f"Geocoding {len(df)} restaurant(s) via BAN API...")
    geocoded = geocode_restaurants(df)
    geocoded = geocoded[OUTPUT_COLUMNS]

    ok = geocoded["latitude"].notna() & geocoded["longitude"].notna()
    failed = (~ok).sum()
    if failed:
        print(f"Warning: {failed} address(es) could not be geocoded.")

    if not ok.any():
        print("No geocoded coordinates — geocoded_restaurants.csv not written.")
        return None

    geocoded.loc[ok].to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {OUTPUT_CSV} ({ok.sum()} restaurant(s))")
    return OUTPUT_CSV


if __name__ == "__main__":
    run_geocoding()
