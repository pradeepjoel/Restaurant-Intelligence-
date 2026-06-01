"""
Audit local Rennes Eco-counter source freshness for the last 7 days.

Run:
    python source_freshness_last7_audit.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rennes_pedestrian_utils import (
    estimate_publication_delay_days,
    latest_available_date,
    markdown_table,
    normalize_raw_source,
    read_rennes_source,
    resolve_source_path,
    source_path_note,
    today_paris,
)

OUTPUT_CSV = Path("source_freshness_last7_audit.csv")
LIVE_API_CSV = Path("rennes_live_api_freshness_last7.csv")
COMBINED_CSV = Path("source_freshness_last7_combined.csv")
REPORT_MD = Path("source_freshness_last7_audit_report.md")


def run() -> None:
    source_path = resolve_source_path()
    raw = read_rennes_source()
    normalized = normalize_raw_source(raw)
    latest_date = latest_available_date(normalized)
    publication_delay = estimate_publication_delay_days(normalized)

    today = today_paris().date()
    audit_dates = pd.date_range(end=today, periods=7, freq="D").date

    rows = []
    for audit_date in audit_dates:
        day = normalized[normalized["dt"].eq(str(audit_date))]
        rows.append(
            {
                "dt": str(audit_date),
                "rows": len(day),
                "non_null_count_rows": int(day["pedestrian_count"].notna().sum()),
                "missing_count_rows": int(day["pedestrian_count"].isna().sum()),
                "counters_present": int(day["counter_id"].dropna().nunique()),
                "data_exists": bool(len(day) > 0),
                "freshness_basis": "local_csv_snapshot_not_live_api",
            }
        )

    audit = pd.DataFrame(rows)
    audit["latest_available_date"] = latest_date.date() if pd.notna(latest_date) else pd.NA
    audit["estimated_publication_delay_days"] = publication_delay
    audit.to_csv(OUTPUT_CSV, index=False)

    combined_note = "- Live API freshness file not found. Run `python rennes_live_api_freshness_check.py` to combine local and live freshness."
    if LIVE_API_CSV.exists():
        live = pd.read_csv(LIVE_API_CSV)
        local_combined = audit.rename(
            columns={
                "dt": "date",
                "rows": "rows_available",
                "non_null_count_rows": "counts_non_null_rows",
                "missing_count_rows": "counts_null_rows",
                "data_exists": "is_complete_or_partial",
            }
        ).copy()
        local_combined["source_basis"] = "local_csv_snapshot"
        local_combined["latest_timestamp_available"] = ""
        local_combined["is_complete_or_partial"] = local_combined["is_complete_or_partial"].map(
            {True: "available_in_snapshot", False: "missing_in_snapshot"}
        )

        live_combined = live.rename(columns={"latest_live_date": "latest_available_date"}).copy()
        live_combined["source_basis"] = "live_api"
        keep_columns = [
            "date",
            "source_basis",
            "rows_available",
            "counts_non_null_rows",
            "counts_null_rows",
            "counters_present",
            "latest_timestamp_available",
            "is_complete_or_partial",
            "latest_available_date",
            "estimated_publication_delay_days",
        ]
        combined = pd.concat(
            [
                local_combined.reindex(columns=keep_columns),
                live_combined.reindex(columns=keep_columns),
            ],
            ignore_index=True,
        )
        combined.to_csv(COMBINED_CSV, index=False)
        combined_note = f"- Combined local/live freshness output: `{COMBINED_CSV}`"

    report = "\n".join(
        [
            "# Source freshness last-7-days audit",
            "",
            f"- Source file: `{source_path}`",
            f"- Path note: {source_path_note(source_path)}",
            "- Freshness is based on local CSV snapshot, not live API.",
            f"- Today used by script: {today}",
            f"- Latest available date with non-null counts: {latest_date.date() if pd.notna(latest_date) else 'n/a'}",
            f"- Estimated publication delay days: {publication_delay}",
            combined_note,
            "",
            "## Last 7 days",
            "",
            markdown_table(audit, max_rows=10),
            "",
            "## Interpretation",
            "",
            "If the latest available date is behind today, features based on actual counts must respect that publication delay. "
            "For example, with a 3-day delay, yesterday's pedestrian count is not point-in-time safe for a same-day forecast.",
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(audit.to_string(index=False))
    print(f"Latest available date: {latest_date.date() if pd.notna(latest_date) else 'n/a'}")
    print(f"Estimated publication delay days: {publication_delay}")
    print("Freshness is based on local CSV snapshot, not live API.")
    print(f"Wrote {OUTPUT_CSV}")
    if LIVE_API_CSV.exists():
        print(f"Wrote {COMBINED_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
