"""
Create chronological train/validation/evaluation splits for Rennes pedestrians.

Run:
    python create_pedestrian_time_series_splits.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rennes_pedestrian_utils import format_date_range, markdown_table

INPUT_CSV = Path("pedestrian_forecasting_vintage_dataset.csv")
OUTPUT_CSV = Path("pedestrian_time_series_splits.csv")
REPORT_MD = Path("pedestrian_time_series_split_report.md")


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run build_pedestrian_vintage_features.py first.")

    data = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
    data = data[data["dt"].notna()].copy()

    unique_dates = pd.Series(sorted(data["dt"].dt.normalize().unique()))
    if unique_dates.empty:
        raise ValueError("No valid dates found in vintage dataset.")

    eval_date_count = max(1, int(np.ceil(len(unique_dates) * 0.20)))
    evaluation_start = pd.Timestamp(unique_dates.iloc[-eval_date_count])
    validation_start_target = evaluation_start - pd.DateOffset(years=1)
    min_date = pd.Timestamp(unique_dates.iloc[0])

    warnings = []
    if validation_start_target <= min_date:
        validation_date_count = max(1, min(eval_date_count, len(unique_dates) - eval_date_count))
        validation_start = pd.Timestamp(unique_dates.iloc[-eval_date_count - validation_date_count])
        warnings.append(
            "Not enough history for exactly 1-year validation; used the available period before evaluation."
        )
    else:
        validation_start = validation_start_target

    conditions = [
        data["dt"] < validation_start,
        (data["dt"] >= validation_start) & (data["dt"] < evaluation_start),
        data["dt"] >= evaluation_start,
    ]
    data["split"] = np.select(conditions, ["train", "validation", "evaluation"], default="unassigned")
    data["split_created_rule"] = "chronological_train_validation_evaluation"
    data["dt"] = data["dt"].dt.date.astype("string")
    data.to_csv(OUTPUT_CSV, index=False)

    split_summary = (
        data.groupby("split")
        .agg(
            rows=("counter_id", "size"),
            start_dt=("dt", "min"),
            end_dt=("dt", "max"),
            counters=("counter_id", "nunique"),
        )
        .reset_index()
    )

    report = "\n".join(
        [
            "# Pedestrian time-series split report",
            "",
            f"- Input rows: {len(data):,}",
            f"- Overall date range: {format_date_range(data)}",
            f"- Unique dates: {len(unique_dates):,}",
            f"- Evaluation split: last 20% of dates, starting {evaluation_start.date()}",
            f"- Validation split: approximately 1 year before evaluation, starting {validation_start.date()}",
            f"- Training split: all rows before validation",
            "",
            "## Warnings",
            "",
            "\n".join(f"- {warning}" for warning in warnings) if warnings else "- None",
            "",
            "## Split summary",
            "",
            markdown_table(split_summary),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(split_summary.to_string(index=False))
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
