"""
Check live Rennes Eco-counter API freshness for the last 7 days.

Source:
    https://rennes-metropole.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco-counter-data/records

Run:
    python rennes_live_api_freshness_check.py
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

from rennes_pedestrian_utils import (
    estimate_publication_delay_days,
    latest_available_date,
    markdown_table,
    normalize_raw_source,
    read_rennes_source,
    today_paris,
)

DATASET_ID = "eco-counter-data"
API_BASE = "https://rennes-metropole.opendatasoft.com/api/explore/v2.1/catalog/datasets"
METADATA_URL = f"{API_BASE}/{DATASET_ID}"
RECORDS_URL = f"{API_BASE}/{DATASET_ID}/records"

OUTPUT_CSV = Path("rennes_live_api_freshness_last7.csv")
REPORT_MD = Path("rennes_live_api_freshness_report.md")

IMPORTANT_COLUMNS = ["date", "isoDate", "counts", "status", "ID", "name", "sens", "counter", "geo"]
API_FIELD_ALIASES = {
    "date": "date",
    "isoDate": "isodate",
    "counts": "counts",
    "status": "status",
    "ID": "id",
    "name": "name",
    "sens": "sens",
    "counter": "counter",
    "geo": "geo",
}


def api_get_json(url: str, params: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    query = f"?{urllib.parse.urlencode(params)}" if params else ""
    request = urllib.request.Request(
        url + query,
        headers={"User-Agent": "restaurant-location-intelligence/rennes-freshness-check"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_metadata() -> dict[str, Any]:
    return api_get_json(METADATA_URL)


def fetch_recent_records(start_date: pd.Timestamp, max_pages: int = 30) -> pd.DataFrame:
    """Fetch newest records until we have moved before the requested start date."""
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100

    for _ in range(max_pages):
        payload = api_get_json(
            RECORDS_URL,
            params={
                "limit": page_size,
                "offset": offset,
                "order_by": "date desc",
            },
        )
        batch = payload.get("results", [])
        if not batch:
            break

        rows.extend(batch)
        batch_dates = pd.to_datetime(
            [record.get("date") for record in batch],
            errors="coerce",
            utc=True,
        ).tz_convert("Europe/Paris")

        if batch_dates.notna().any() and batch_dates.min().date() < start_date.date():
            break
        offset += len(batch)

    return pd.DataFrame(rows)


def normalize_live_records(records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "isodate",
                "counts",
                "status",
                "id",
                "name",
                "sens",
                "counter",
                "geo",
                "datetime",
                "dt",
            ]
        )

    normalized = records.copy()
    normalized["datetime"] = pd.to_datetime(
        normalized["date"],
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Europe/Paris")
    normalized["dt"] = normalized["datetime"].dt.date.astype("string")
    normalized["counts"] = pd.to_numeric(normalized.get("counts"), errors="coerce")

    if "geo" in normalized.columns:
        normalized["latitude"] = normalized["geo"].apply(
            lambda value: value.get("lat") if isinstance(value, dict) else pd.NA
        )
        normalized["longitude"] = normalized["geo"].apply(
            lambda value: value.get("lon") if isinstance(value, dict) else pd.NA
        )

    return normalized


def local_latest_date() -> pd.Timestamp | pd.NaT:
    try:
        raw = read_rennes_source()
        normalized = normalize_raw_source(raw)
        return latest_available_date(normalized)
    except Exception:
        return pd.NaT


def metadata_column_check(metadata: dict[str, Any], records: pd.DataFrame) -> pd.DataFrame:
    metadata_fields = {field.get("name") for field in metadata.get("fields", [])}
    record_fields = set(records.columns)

    rows = []
    for expected in IMPORTANT_COLUMNS:
        api_field = API_FIELD_ALIASES[expected]
        rows.append(
            {
                "expected_column": expected,
                "api_field": api_field,
                "present_in_metadata": api_field in metadata_fields,
                "present_in_recent_records": api_field in record_fields,
            }
        )
    return pd.DataFrame(rows)


def build_last7_table(records: pd.DataFrame, today: pd.Timestamp) -> tuple[pd.DataFrame, pd.Timestamp | pd.NaT]:
    audit_dates = pd.date_range(end=today.date(), periods=7, freq="D").date
    records = records[records["dt"].isin([str(day) for day in audit_dates])].copy()

    expected_complete_rows = 0
    if not records.empty:
        non_today = records[records["dt"].ne(str(today.date()))]
        daily_rows = non_today.groupby("dt").size()
        if not daily_rows.empty:
            expected_complete_rows = int(daily_rows.max())

    rows = []
    for audit_date in audit_dates:
        day = records[records["dt"].eq(str(audit_date))]
        latest_ts = day["datetime"].max() if not day.empty else pd.NaT
        rows_available = len(day)
        counts_non_null = int(day["counts"].notna().sum()) if "counts" in day.columns else 0
        counts_null = int(day["counts"].isna().sum()) if "counts" in day.columns else 0
        counters = sorted(day["counter"].dropna().astype(str).unique().tolist()) if "counter" in day.columns else []

        if rows_available == 0:
            completeness = "missing"
        elif counts_null > 0:
            completeness = "partial_null_counts"
        elif expected_complete_rows and rows_available < expected_complete_rows:
            completeness = "partial"
        else:
            completeness = "complete"

        rows.append(
            {
                "date": str(audit_date),
                "rows_available": rows_available,
                "counts_non_null_rows": counts_non_null,
                "counts_null_rows": counts_null,
                "counters_present": len(counters),
                "counter_ids_present": ", ".join(counters),
                "latest_timestamp_available": latest_ts.isoformat() if pd.notna(latest_ts) else "",
                "is_complete_or_partial": completeness,
                "expected_complete_rows_per_day": expected_complete_rows,
            }
        )

    latest_non_null = records.dropna(subset=["counts"])["datetime"].max() if not records.empty else pd.NaT
    return pd.DataFrame(rows), latest_non_null


def safe_lag_recommendation(delay_days: int, latest_complete_delay_days: int | None) -> tuple[str, str]:
    if delay_days == 0:
        api_rule = (
            "Live API has at least partial data for today. Do not use current-day actual counts as features. "
            "Use lag_1d only after confirming the prior day is complete at extraction time."
        )
    elif delay_days <= 1:
        api_rule = "Use lag_1d if the previous day is complete; otherwise fall back to lag_3d or lag_7d."
    elif delay_days <= 3:
        api_rule = "Use lag_3d or lag_7d for conservative point-in-time features."
    else:
        api_rule = "Use lag_7d or longer unless a live freshness check proves shorter lags are published."

    if latest_complete_delay_days is None:
        lag_1d_rule = "pedestrian_lag_1d is unsafe until a complete prior day can be verified."
    elif latest_complete_delay_days <= 1:
        lag_1d_rule = (
            "pedestrian_lag_1d is conditionally safe for forecasts run after the previous day is complete. "
            "It remains unsafe for forecasts made before that freshness check."
        )
    else:
        lag_1d_rule = (
            f"pedestrian_lag_1d is unsafe for this source timing; latest complete day is {latest_complete_delay_days} days behind."
        )

    return api_rule, lag_1d_rule


def failure_outputs(error: Exception) -> None:
    today = today_paris()
    audit_dates = pd.date_range(end=today.date(), periods=7, freq="D").date
    fallback = pd.DataFrame(
        {
            "date": [str(day) for day in audit_dates],
            "rows_available": 0,
            "counts_non_null_rows": 0,
            "counts_null_rows": 0,
            "counters_present": 0,
            "counter_ids_present": "",
            "latest_timestamp_available": "",
            "is_complete_or_partial": "api_failed",
            "expected_complete_rows_per_day": 0,
        }
    )
    fallback.to_csv(OUTPUT_CSV, index=False)

    local_latest = local_latest_date()
    report = "\n".join(
        [
            "# Rennes live API freshness report",
            "",
            "- API status: failed",
            f"- Endpoint: `{RECORDS_URL}`",
            f"- Error: `{type(error).__name__}: {error}`",
            f"- Latest local CSV date: {local_latest.date() if pd.notna(local_latest) else 'n/a'}",
            "",
            "The live API check failed, so the existing local CSV snapshot remains the fallback. "
            "Do not shorten lag assumptions until the live source can be checked again.",
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print("API status: failed")
    print(f"Error: {type(error).__name__}: {error}")
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


def run() -> None:
    try:
        today = today_paris()
        start_date = today - pd.Timedelta(days=6)
        metadata = fetch_metadata()
        recent_raw = fetch_recent_records(start_date=start_date)
        recent = normalize_live_records(recent_raw)

        last7, latest_live_timestamp = build_last7_table(recent, today)
        latest_live_date = (
            pd.Timestamp(latest_live_timestamp).date() if pd.notna(latest_live_timestamp) else pd.NaT
        )
        latest_local = local_latest_date()
        publication_delay = (
            max((today.date() - latest_live_date).days, 0) if pd.notna(latest_live_timestamp) else None
        )

        complete_days = last7[last7["is_complete_or_partial"].eq("complete")]
        latest_complete_date = pd.to_datetime(complete_days["date"], errors="coerce").max()
        latest_complete_delay = (
            max((today.date() - latest_complete_date.date()).days, 0)
            if pd.notna(latest_complete_date)
            else None
        )
        api_rule, lag_1d_rule = safe_lag_recommendation(
            int(publication_delay) if publication_delay is not None else 999,
            latest_complete_delay,
        )

        column_check = metadata_column_check(metadata, recent_raw)
        last7["latest_live_date"] = latest_live_date if pd.notna(latest_live_timestamp) else pd.NA
        last7["latest_local_csv_date"] = latest_local.date() if pd.notna(latest_local) else pd.NA
        last7["estimated_publication_delay_days"] = publication_delay
        last7.to_csv(OUTPUT_CSV, index=False)

        today_row = last7[last7["date"].eq(str(today.date()))]
        yesterday = today.date() - pd.Timedelta(days=1)
        yesterday_row = last7[last7["date"].eq(str(yesterday))]
        today_status = (
            today_row["is_complete_or_partial"].iloc[0] if not today_row.empty else "missing"
        )
        yesterday_status = (
            yesterday_row["is_complete_or_partial"].iloc[0] if not yesterday_row.empty else "missing"
        )

        records_count = metadata.get("metas", {}).get("default", {}).get("records_count")
        modified = metadata.get("metas", {}).get("default", {}).get("modified")
        data_processed = metadata.get("metas", {}).get("default", {}).get("data_processed")

        report = "\n".join(
            [
                "# Rennes live API freshness report",
                "",
                "- API status: success",
                f"- Dataset: `{DATASET_ID}`",
                f"- Metadata endpoint: `{METADATA_URL}`",
                f"- Records endpoint: `{RECORDS_URL}`",
                f"- Metadata records count: {records_count}",
                f"- Metadata modified: {modified}",
                f"- Metadata data_processed: {data_processed}",
                f"- Today used by script: {today.date()}",
                f"- Latest live API timestamp: {latest_live_timestamp.isoformat() if pd.notna(latest_live_timestamp) else 'n/a'}",
                f"- Latest live API date: {latest_live_date if pd.notna(latest_live_timestamp) else 'n/a'}",
                f"- Latest complete live API date: {latest_complete_date.date() if pd.notna(latest_complete_date) else 'n/a'}",
                f"- Latest local CSV date: {latest_local.date() if pd.notna(latest_local) else 'n/a'}",
                f"- Estimated publication delay days from live latest date: {publication_delay}",
                f"- Estimated complete-day delay days: {latest_complete_delay}",
                "",
                "## Why live API freshness matters",
                "",
                "The local CSV snapshot can be stale even when the source API has newer records. "
                "A point-in-time forecasting table should use features only when the source had already published them at prediction time.",
                "",
                "## Availability summary",
                "",
                f"- Today's data availability: {today_status}",
                f"- Yesterday's data availability: {yesterday_status}",
                f"- Safe lag recommendation: {api_rule}",
                f"- `pedestrian_lag_1d`: {lag_1d_rule}",
                "",
                "## Last 7 days completeness",
                "",
                markdown_table(last7, max_rows=10),
                "",
                "## Required column check",
                "",
                markdown_table(column_check, max_rows=20),
                "",
                "## Modeling recommendation",
                "",
                "For a daily or day-ahead model, prefer lag features that are proven available at extraction time. "
                "The live API currently supports checking whether `lag_1d` is safe, but the model pipeline should still run this freshness check before enabling it. "
                "For robust offline training without source vintages, `lag_7d` remains the safest baseline.",
                "",
            ]
        )
        REPORT_MD.write_text(report, encoding="utf-8")

        print("API status: success")
        print(f"Latest live API timestamp: {latest_live_timestamp.isoformat() if pd.notna(latest_live_timestamp) else 'n/a'}")
        print(f"Latest live API date: {latest_live_date if pd.notna(latest_live_timestamp) else 'n/a'}")
        print(f"Latest complete live API date: {latest_complete_date.date() if pd.notna(latest_complete_date) else 'n/a'}")
        print(f"Latest local CSV date: {latest_local.date() if pd.notna(latest_local) else 'n/a'}")
        print(f"Estimated publication delay days: {publication_delay}")
        print("Last 7 days:")
        print(last7.to_string(index=False))
        print(f"Recommendation: {api_rule}")
        print(f"pedestrian_lag_1d: {lag_1d_rule}")
        print(f"Wrote {OUTPUT_CSV}")
        print(f"Wrote {REPORT_MD}")

    except Exception as error:
        failure_outputs(error)


if __name__ == "__main__":
    run()
