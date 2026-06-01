"""
Inspect the Rennes Eco-counter source CSV.

Run:
    python inspect_rennes_ecocounter_source.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rennes_pedestrian_utils import (
    detect_timestamp_column,
    estimate_publication_delay_days,
    format_date_range,
    latest_available_date,
    markdown_table,
    normalize_raw_source,
    read_rennes_source,
    resolve_source_path,
    source_path_note,
)

REPORT_PATH = Path("rennes_ecocounter_source_report.md")


def run() -> None:
    source_path = resolve_source_path()
    raw = read_rennes_source()
    normalized = normalize_raw_source(raw)

    timestamp_column = detect_timestamp_column(raw)
    target_column = "counts" if "counts" in raw.columns else "missing"
    latest_date = latest_available_date(normalized)
    publication_delay = estimate_publication_delay_days(normalized)

    unique_counters = int(normalized["counter_id"].dropna().nunique())
    null_summary = raw.isna().sum().reset_index()
    null_summary.columns = ["column", "null_count"]

    print(f"Source file: {source_path}")
    print(source_path_note(source_path))
    print(f"Row count: {len(raw):,}")
    print(f"Columns: {list(raw.columns)}")
    print("Dtypes:")
    print(raw.dtypes.to_string())
    print(f"Detected date column: {timestamp_column}")
    print(f"Detected target column: {target_column}")
    print(f"Unique counters: {unique_counters:,}")
    print(f"Date range: {format_date_range(normalized)}")
    print(f"Null counts in target: {int(normalized['pedestrian_count'].isna().sum()):,}")
    print(f"Rows with missing geo: {int(normalized[['latitude', 'longitude']].isna().any(axis=1).sum()):,}")
    print(f"Latest available date: {latest_date.date() if pd.notna(latest_date) else 'n/a'}")
    print(f"Estimated publication delay days: {publication_delay}")
    print("Sample rows:")
    print(normalized.head(10).to_string(index=False))

    report = "\n".join(
        [
            "# Rennes Eco-counter source report",
            "",
            f"- Source file: `{source_path}`",
            f"- Path note: {source_path_note(source_path)}",
            f"- Row count: {len(raw):,}",
            f"- Columns: {', '.join(raw.columns)}",
            f"- Detected date column: `{timestamp_column}`",
            f"- Detected target column: `{target_column}`",
            f"- Unique counters: {unique_counters:,}",
            f"- Date range: {format_date_range(normalized)}",
            f"- Latest available date: {latest_date.date() if pd.notna(latest_date) else 'n/a'}",
            f"- Estimated publication delay days: {publication_delay}",
            f"- Null target counts: {int(normalized['pedestrian_count'].isna().sum()):,}",
            f"- Rows with missing geo: {int(normalized[['latitude', 'longitude']].isna().any(axis=1).sum()):,}",
            "",
            "Freshness is based on local CSV snapshot, not live API.",
            "",
            "## Dtypes",
            "",
            "```text",
            raw.dtypes.to_string(),
            "```",
            "",
            "## Null counts",
            "",
            markdown_table(null_summary),
            "",
            "## Sample normalized rows",
            "",
            markdown_table(
                normalized[
                    [
                        "counter_id",
                        "counter_name",
                        "dt",
                        "datetime",
                        "hour",
                        "hour_bucket",
                        "pedestrian_count",
                        "latitude",
                        "longitude",
                    ]
                ],
                max_rows=10,
            ),
            "",
        ]
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    run()
