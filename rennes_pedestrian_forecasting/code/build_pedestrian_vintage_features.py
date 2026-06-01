"""
Build point-in-time-safe lag and rolling features for Rennes pedestrian counts.

The input table is hourly. For forecasting stability, this script aggregates to
counter_id + date + hour_bucket before creating lag features.

Run:
    python build_pedestrian_vintage_features.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rennes_pedestrian_utils import HOUR_BUCKET_ORDER, format_date_range, markdown_table

INPUT_CSV = Path("pedestrian_target_table.csv")
LIVE_API_FRESHNESS_CSV = Path("rennes_live_api_freshness_last7.csv")
OUTPUT_CSV = Path("pedestrian_forecasting_vintage_dataset.csv")
REPORT_MD = Path("pedestrian_vintage_features_report.md")
SAFE_LAG_DAYS = [7, 14]
SAFE_ROLLING_WINDOWS = [7, 28]


def _safe_lag_value(series: pd.Series, prediction_date: pd.Timestamp, lag_days: int, delay_days: int) -> float:
    source_date = prediction_date - pd.Timedelta(days=lag_days)
    if source_date >= prediction_date:
        return np.nan
    available_at = source_date + pd.Timedelta(days=delay_days)
    if available_at > prediction_date:
        return np.nan
    return float(series.get(source_date, np.nan))


def _safe_rolling_value(
    series: pd.Series,
    prediction_date: pd.Timestamp,
    window_days: int,
    delay_days: int,
) -> float:
    # Current-day target values are never used as features for same-day/day-ahead
    # forecasts. Even if the live API has partial records today, a full-day
    # count is not known at prediction time.
    latest_safe_source_date = min(
        prediction_date - pd.Timedelta(days=1),
        prediction_date - pd.Timedelta(days=delay_days),
    )
    earliest_source_date = latest_safe_source_date - pd.Timedelta(days=window_days - 1)
    values = series.loc[
        (series.index >= earliest_source_date) & (series.index <= latest_safe_source_date)
    ]
    return float(values.mean()) if len(values) else np.nan


def build_daily_bucket_table(target: pd.DataFrame) -> pd.DataFrame:
    target["dt"] = pd.to_datetime(target["dt"], errors="coerce")
    target["pedestrian_count"] = pd.to_numeric(target["pedestrian_count"], errors="coerce")
    target["publication_delay_days"] = pd.to_numeric(
        target["publication_delay_days"], errors="coerce"
    ).fillna(0).astype(int)

    grouped = (
        target.dropna(subset=["counter_id", "dt", "hour_bucket", "pedestrian_count"])
        .groupby(["counter_id", "dt", "hour_bucket"], as_index=False)
        .agg(
            counter_name=("counter_name", "first"),
            pedestrian_count=("pedestrian_count", "sum"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            source_name=("source_name", "first"),
            publication_delay_days=("publication_delay_days", "max"),
        )
    )
    grouped["hour_bucket_order"] = grouped["hour_bucket"].map(HOUR_BUCKET_ORDER)
    grouped["year"] = grouped["dt"].dt.year
    grouped["month"] = grouped["dt"].dt.month
    grouped["day_of_week"] = grouped["dt"].dt.dayofweek + 1
    grouped["is_weekend"] = grouped["day_of_week"].isin([6, 7])
    return grouped.sort_values(["counter_id", "hour_bucket_order", "dt"]).reset_index(drop=True)


def live_publication_delay() -> dict[str, object]:
    """Read live freshness and choose a conservative complete-day delay."""
    if not LIVE_API_FRESHNESS_CSV.exists():
        return {
            "delay_days": None,
            "raw_live_delay_days": None,
            "complete_day_delay_days": None,
            "latest_live_date": None,
            "latest_complete_live_date": None,
            "source": "target_table_publication_delay_days",
            "warning": f"{LIVE_API_FRESHNESS_CSV} not found; using target table delay.",
        }

    live = pd.read_csv(LIVE_API_FRESHNESS_CSV)
    raw_delay = pd.to_numeric(live.get("estimated_publication_delay_days"), errors="coerce").dropna()
    raw_delay_days = int(raw_delay.max()) if not raw_delay.empty else None

    live_dates = pd.to_datetime(live.get("latest_live_date"), errors="coerce")
    latest_live_date = live_dates.max().date() if live_dates.notna().any() else None
    today = pd.to_datetime(live["date"], errors="coerce").max().date()

    complete = live[live["is_complete_or_partial"].eq("complete")].copy()
    complete_dates = pd.to_datetime(complete["date"], errors="coerce")
    latest_complete = complete_dates.max().date() if complete_dates.notna().any() else None
    complete_delay_days = (today - latest_complete).days if latest_complete is not None else None

    # Use complete-day delay for daily full-count forecasting. Enforce at least
    # one day because current-day pedestrian_count is the target, not a feature.
    candidate_delays = [
        value
        for value in [raw_delay_days, complete_delay_days, 1]
        if value is not None
    ]
    delay_days = max(candidate_delays)

    return {
        "delay_days": int(delay_days),
        "raw_live_delay_days": raw_delay_days,
        "complete_day_delay_days": complete_delay_days,
        "latest_live_date": latest_live_date,
        "latest_complete_live_date": latest_complete,
        "source": "rennes_live_api_freshness_last7.csv",
        "warning": None,
    }


def apply_publication_delay(grouped: pd.DataFrame, delay_info: dict[str, object]) -> pd.DataFrame:
    grouped = grouped.copy()
    fallback_delay = int(grouped["publication_delay_days"].max()) if "publication_delay_days" in grouped else 0
    delay_days = delay_info["delay_days"]
    if delay_days is None:
        delay_days = fallback_delay
    grouped["publication_delay_days"] = int(delay_days)
    grouped["publication_delay_source"] = str(delay_info["source"])
    grouped["live_estimated_publication_delay_days"] = delay_info["raw_live_delay_days"]
    grouped["live_complete_day_delay_days"] = delay_info["complete_day_delay_days"]
    grouped["latest_live_api_date"] = delay_info["latest_live_date"]
    grouped["latest_complete_live_api_date"] = delay_info["latest_complete_live_date"]
    return grouped


def add_vintage_features(grouped: pd.DataFrame, delay_days: int) -> pd.DataFrame:
    feature_frames = []

    for (counter_id, hour_bucket), group in grouped.groupby(["counter_id", "hour_bucket"], dropna=False):
        group = group.sort_values("dt").copy()
        series = group.set_index("dt")["pedestrian_count"].sort_index()

        lag_values = {lag: [] for lag in SAFE_LAG_DAYS}
        rolling_values = {window: [] for window in SAFE_ROLLING_WINDOWS}
        latest_source_dates = []

        for prediction_date in group["dt"]:
            prediction_date = pd.Timestamp(prediction_date)
            latest_safe_source_date = min(
                prediction_date - pd.Timedelta(days=1),
                prediction_date - pd.Timedelta(days=delay_days),
            )
            latest_source_dates.append(latest_safe_source_date.date())
            for lag in SAFE_LAG_DAYS:
                lag_values[lag].append(_safe_lag_value(series, prediction_date, lag, delay_days))
            for window in SAFE_ROLLING_WINDOWS:
                rolling_values[window].append(
                    _safe_rolling_value(series, prediction_date, window, delay_days)
                )

        group["latest_source_date_available_for_features"] = latest_source_dates
        for lag in SAFE_LAG_DAYS:
            group[f"pedestrian_lag_safe_{lag}d"] = lag_values[lag]
        for window in SAFE_ROLLING_WINDOWS:
            group[f"pedestrian_rolling_safe_{window}d"] = rolling_values[window]
        feature_frames.append(group)

    return pd.concat(feature_frames, ignore_index=True).sort_values(
        ["counter_id", "dt", "hour_bucket_order"]
    )


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run build_pedestrian_target_table.py first.")

    target = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    delay_info = live_publication_delay()
    grouped = build_daily_bucket_table(target)
    grouped = apply_publication_delay(grouped, delay_info)
    delay_days = int(grouped["publication_delay_days"].max())
    vintage = add_vintage_features(grouped, delay_days)
    vintage["dt"] = vintage["dt"].dt.date.astype("string")
    vintage.to_csv(OUTPUT_CSV, index=False)

    null_features = vintage[
        [
            "pedestrian_lag_safe_7d",
            "pedestrian_lag_safe_14d",
            "pedestrian_rolling_safe_7d",
            "pedestrian_rolling_safe_28d",
        ]
    ].isna().sum().reset_index()
    null_features.columns = ["feature", "null_count"]

    report = "\n".join(
        [
            "# Pedestrian vintage feature report",
            "",
            f"- Input rows: {len(target):,}",
            f"- Output rows: {len(vintage):,}",
            f"- Date range: {format_date_range(vintage)}",
            f"- Counters: {vintage['counter_id'].nunique():,}",
            f"- Hour buckets: {vintage['hour_bucket'].nunique():,}",
            f"- Publication delay used for safe features: {delay_days} day(s)",
            f"- Delay source: {delay_info['source']}",
            f"- Raw live API latest-date delay: {delay_info['raw_live_delay_days']}",
            f"- Live API complete-day delay: {delay_info['complete_day_delay_days']}",
            f"- Latest live API date: {delay_info['latest_live_date']}",
            f"- Latest complete live API date: {delay_info['latest_complete_live_date']}",
            f"- Warning: {delay_info['warning'] or 'None'}",
            "",
            "Lag and rolling features use only values whose source date would be available before the prediction date. "
            "The old `pedestrian_lag_1d`, `pedestrian_lag_7d`, `pedestrian_rolling_7d`, and `pedestrian_rolling_28d` columns were removed and replaced with explicitly safe feature names.",
            "",
            "Unsafe short lags removed: `pedestrian_lag_1d`, `pedestrian_lag_2d`, `pedestrian_lag_3d`.",
            "Safe features created: `pedestrian_lag_safe_7d`, `pedestrian_lag_safe_14d`, `pedestrian_rolling_safe_7d`, `pedestrian_rolling_safe_28d`.",
            "",
            "## Feature null counts",
            "",
            markdown_table(null_features),
            "",
            "## Sample rows",
            "",
            markdown_table(vintage.head(10)),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Input rows: {len(target):,}")
    print(f"Output vintage rows: {len(vintage):,}")
    print(f"Date range: {format_date_range(vintage)}")
    print(f"Publication delay used: {delay_days}")
    print("Unsafe lags removed: pedestrian_lag_1d, pedestrian_lag_2d, pedestrian_lag_3d")
    print(
        "Safe lags created: pedestrian_lag_safe_7d, pedestrian_lag_safe_14d, "
        "pedestrian_rolling_safe_7d, pedestrian_rolling_safe_28d"
    )
    print("Feature null counts:")
    print(null_features.to_string(index=False))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
