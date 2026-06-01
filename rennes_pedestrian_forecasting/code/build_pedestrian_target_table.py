"""
Normalize Rennes Eco-counter rows into a pedestrian target table.

Run:
    python build_pedestrian_target_table.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rennes_pedestrian_utils import (
    SOURCE_NAME,
    estimate_publication_delay_days,
    format_date_range,
    markdown_table,
    normalize_raw_source,
    read_rennes_source,
    resolve_source_path,
    source_path_note,
)

OUTPUT_CSV = Path("pedestrian_target_table.csv")
REPORT_MD = Path("pedestrian_target_table_report.md")


def run() -> None:
    source_path = resolve_source_path()
    raw = read_rennes_source()
    normalized = normalize_raw_source(raw)
    publication_delay = estimate_publication_delay_days(normalized)
    if publication_delay is None:
        publication_delay = 0

    valid_target = normalized[normalized["pedestrian_count"].notna()].copy()
    valid_target = valid_target[valid_target["datetime"].notna()].copy()

    valid_target["available_at"] = (
        pd.to_datetime(valid_target["dt"], errors="coerce")
        + pd.to_timedelta(publication_delay, unit="D")
    ).dt.date.astype("string")
    valid_target["publication_delay_days"] = publication_delay
    valid_target["source_name"] = SOURCE_NAME

    output_columns = [
        "counter_id",
        "counter_name",
        "dt",
        "datetime",
        "hour",
        "hour_bucket",
        "pedestrian_count",
        "latitude",
        "longitude",
        "source_name",
        "available_at",
        "publication_delay_days",
    ]
    output = valid_target[output_columns].copy()
    output = output.sort_values(["counter_id", "datetime", "hour_bucket"]).reset_index(drop=True)
    output.to_csv(OUTPUT_CSV, index=False)

    missing_target_rows = int(normalized["pedestrian_count"].isna().sum())
    missing_geo_rows = int(output[["latitude", "longitude"]].isna().any(axis=1).sum())
    counter_count = int(output["counter_id"].dropna().nunique())

    report = "\n".join(
        [
            "# Pedestrian target table report",
            "",
            f"- Source file: `{source_path}`",
            f"- Path note: {source_path_note(source_path)}",
            f"- Raw rows: {len(raw):,}",
            f"- Output rows: {len(output):,}",
            f"- Excluded rows with missing target or timestamp: {len(raw) - len(output):,}",
            f"- Missing target rows in source: {missing_target_rows:,}",
            f"- Output rows with missing geo: {missing_geo_rows:,}",
            f"- Counters in output: {counter_count:,}",
            f"- Date range: {format_date_range(output)}",
            f"- Estimated publication delay days: {publication_delay}",
            "",
            "Missing pedestrian counts are not filled blindly. Rows without a usable target are excluded from the model target table.",
            "",
            "## Sample rows",
            "",
            markdown_table(output.head(10)),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Raw rows: {len(raw):,}")
    print(f"Output target rows: {len(output):,}")
    print(f"Counters: {counter_count:,}")
    print(f"Date range: {format_date_range(output)}")
    print(f"Missing target rows excluded: {missing_target_rows:,}")
    print(f"Rows with missing geo in output: {missing_geo_rows:,}")
    print(f"Estimated publication delay days: {publication_delay}")
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
