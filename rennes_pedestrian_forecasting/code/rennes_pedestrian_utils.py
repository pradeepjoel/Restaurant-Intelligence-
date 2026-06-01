"""
Shared helpers for the Rennes Eco-counter pedestrian forecasting scripts.

The helpers keep the individual scripts short and make the point-in-time
rules consistent across inspection, freshness, feature building, and modeling.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data_sources"
PREFERRED_SOURCE = DATA_DIR / "rennes_ecocounter.csv"
FALLBACK_SOURCE = BASE_DIR / "rennes_ecocounter.csv"
SOURCE_NAME = "rennes_ecocounter_local_csv"
TIMEZONE = "Europe/Paris"

HOUR_BUCKETS = [
    "overnight",
    "early_morning",
    "morning",
    "lunch",
    "afternoon",
    "evening",
    "night",
]

HOUR_BUCKET_ORDER = {bucket: order for order, bucket in enumerate(HOUR_BUCKETS)}


def resolve_source_path() -> Path:
    """Prefer the documented data_sources path, but support the current root file."""
    if PREFERRED_SOURCE.exists():
        return PREFERRED_SOURCE
    if FALLBACK_SOURCE.exists():
        return FALLBACK_SOURCE
    raise FileNotFoundError(
        f"Expected {PREFERRED_SOURCE} or fallback {FALLBACK_SOURCE}, but neither exists."
    )


def source_path_note(path: Path) -> str:
    if path == PREFERRED_SOURCE:
        return "Using documented source path: data_sources/rennes_ecocounter.csv"
    return (
        "Using fallback source path: rennes_ecocounter.csv. "
        "The requested data_sources/rennes_ecocounter.csv file is not present."
    )


def read_rennes_source() -> pd.DataFrame:
    path = resolve_source_path()
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", low_memory=False)


def detect_timestamp_column(df: pd.DataFrame) -> str:
    for column in ["date", "isoDate"]:
        if column in df.columns and df[column].notna().any():
            return column
    raise ValueError("No usable timestamp column found. Expected `date` or `isoDate`.")


def parse_timestamp(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.dt.tz_convert(TIMEZONE).dt.tz_localize(None)


def parse_geo(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "geo" not in result.columns:
        result["latitude"] = np.nan
        result["longitude"] = np.nan
        return result

    geo = result["geo"].astype("string").str.split(",", n=1, expand=True)
    result["latitude"] = pd.to_numeric(geo[0].str.strip(), errors="coerce")
    result["longitude"] = pd.to_numeric(geo[1].str.strip(), errors="coerce")
    return result


def hour_bucket_from_hour(hour: pd.Series) -> pd.Series:
    conditions = [
        hour.between(0, 5, inclusive="both"),
        hour.between(6, 8, inclusive="both"),
        hour.between(9, 11, inclusive="both"),
        hour.between(12, 14, inclusive="both"),
        hour.between(15, 17, inclusive="both"),
        hour.between(18, 20, inclusive="both"),
        hour.between(21, 23, inclusive="both"),
    ]
    return pd.Series(np.select(conditions, HOUR_BUCKETS, default=pd.NA), index=hour.index)


def normalize_raw_source(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, target, coordinates, and model-friendly identifiers."""
    timestamp_column = detect_timestamp_column(df)
    normalized = parse_geo(df)
    normalized["datetime"] = parse_timestamp(normalized[timestamp_column])
    normalized["dt"] = normalized["datetime"].dt.date.astype("string")
    normalized["hour"] = normalized["datetime"].dt.hour
    normalized["hour_bucket"] = hour_bucket_from_hour(normalized["hour"])
    normalized["pedestrian_count"] = pd.to_numeric(normalized.get("counts"), errors="coerce")

    if "counter" in normalized.columns:
        counter_id = normalized["counter"].astype("string")
    elif "ID" in normalized.columns:
        counter_id = normalized["ID"].astype("string")
    else:
        counter_id = pd.Series(pd.NA, index=normalized.index, dtype="string")

    fallback_id = normalized.get("ID", pd.Series(pd.NA, index=normalized.index)).astype("string")
    normalized["counter_id"] = counter_id.fillna(fallback_id)
    normalized["counter_name"] = normalized.get(
        "name", pd.Series(pd.NA, index=normalized.index)
    ).astype("string")
    normalized["source_name"] = SOURCE_NAME
    return normalized


def latest_available_date(normalized: pd.DataFrame) -> pd.Timestamp | pd.NaT:
    valid = normalized.dropna(subset=["pedestrian_count", "datetime"])
    if valid.empty:
        return pd.NaT
    return pd.Timestamp(valid["datetime"].dt.date.max())


def today_paris() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TIMEZONE).normalize().tz_localize(None)


def estimate_publication_delay_days(normalized: pd.DataFrame) -> int | None:
    latest = latest_available_date(normalized)
    if pd.isna(latest):
        return None
    delay = (today_paris().date() - latest.date()).days
    return max(int(delay), 0)


def format_date_range(df: pd.DataFrame, column: str = "dt") -> str:
    if column not in df.columns:
        return "n/a"
    values = pd.to_datetime(df[column], errors="coerce")
    if values.isna().all():
        return "n/a"
    return f"{values.min().date()} to {values.max().date()}"


def metric_summary(actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float | int]:
    actual_series = pd.Series(list(actual), dtype="float64")
    predicted_series = pd.Series(list(predicted), dtype="float64")
    valid = actual_series.notna() & predicted_series.notna()
    if valid.sum() == 0:
        return {
            "rows": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "WAPE": np.nan,
            "MAPE": np.nan,
            "Bias": np.nan,
        }

    errors = predicted_series[valid] - actual_series[valid]
    abs_errors = errors.abs()
    actual_valid = actual_series[valid]
    actual_sum = actual_valid.sum()
    non_zero = actual_series[valid].abs() > 0
    mape = (
        (abs_errors[non_zero] / actual_valid[non_zero].abs()).mean() * 100
        if non_zero.any()
        else np.nan
    )
    wape = abs_errors.sum() / actual_sum if actual_sum else np.nan
    bias = errors.sum() / actual_sum if actual_sum else np.nan
    return {
        "rows": int(valid.sum()),
        "MAE": float(abs_errors.mean()),
        "RMSE": float(np.sqrt((errors**2).mean())),
        "WAPE": float(wape) if pd.notna(wape) else np.nan,
        "MAPE": float(mape) if pd.notna(mape) else np.nan,
        "Bias": float(bias) if pd.notna(bias) else np.nan,
    }


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    sample = df.head(max_rows)
    header = "| " + " | ".join(sample.columns) + " |"
    separator = "| " + " | ".join("---" for _ in sample.columns) + " |"
    rows = []
    for _, row in sample.iterrows():
        rows.append("| " + " | ".join(markdown_cell(row[column]) for column in sample.columns) + " |")
    return "\n".join([header, separator, *rows])


def markdown_cell(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("\n", " ").replace("|", "\\|")
