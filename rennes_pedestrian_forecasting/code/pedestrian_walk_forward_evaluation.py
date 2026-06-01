"""
Daily walk-forward evaluation for Rennes pedestrian forecasts.

For each evaluation day, this script trains only on rows before that day and
predicts the next day for each counter/hour_bucket. The V1 forecast is an
explicitly point-in-time-safe 7-day lag baseline with a training-history median
fallback.

Run:
    python pedestrian_walk_forward_evaluation.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rennes_pedestrian_utils import markdown_table, metric_summary

INPUT_CSV = Path("pedestrian_time_series_splits.csv")
OUTPUT_CSV = Path("pedestrian_walk_forward_predictions.csv")
REPORT_MD = Path("pedestrian_walk_forward_evaluation_report.md")

TARGET = "pedestrian_count"


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run create_pedestrian_time_series_splits.py first.")

    data = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
    data = data.dropna(subset=["dt", TARGET]).copy()
    evaluation_dates = sorted(data.loc[data["split"].eq("evaluation"), "dt"].unique())

    prediction_frames = []
    for evaluation_date in evaluation_dates:
        evaluation_date = pd.Timestamp(evaluation_date)
        train = data[data["dt"] < evaluation_date].copy()
        test = data[data["dt"].eq(evaluation_date)].copy()
        if train.empty or test.empty:
            continue

        median_by_group = (
            train.groupby(["counter_id", "hour_bucket"]) [TARGET]
            .median()
            .rename("training_group_median")
            .reset_index()
        )
        test = test.merge(median_by_group, on=["counter_id", "hour_bucket"], how="left")
        test["prediction"] = test["pedestrian_lag_safe_7d"].fillna(test["training_group_median"])
        test["prediction_model"] = "lag_safe_7d_with_training_median_fallback"
        test["trained_rows_before_prediction"] = len(train)
        test["prediction_date"] = evaluation_date.date()
        prediction_frames.append(
            test[
                [
                    "counter_id",
                    "counter_name",
                    "dt",
                    "hour_bucket",
                    TARGET,
                    "prediction",
                    "prediction_model",
                    "pedestrian_lag_safe_7d",
                    "training_group_median",
                    "trained_rows_before_prediction",
                    "prediction_date",
                ]
            ]
        )

    predictions = (
        pd.concat(prediction_frames, ignore_index=True)
        if prediction_frames
        else pd.DataFrame(
            columns=[
                "counter_id",
                "counter_name",
                "dt",
                "hour_bucket",
                TARGET,
                "prediction",
                "prediction_model",
                "pedestrian_lag_safe_7d",
                "training_group_median",
                "trained_rows_before_prediction",
                "prediction_date",
            ]
        )
    )
    if not predictions.empty:
        predictions["dt"] = pd.to_datetime(predictions["dt"]).dt.date.astype("string")
    predictions.to_csv(OUTPUT_CSV, index=False)

    metrics = pd.DataFrame([metric_summary(predictions[TARGET], predictions["prediction"])])
    report = "\n".join(
        [
            "# Pedestrian walk-forward evaluation report",
            "",
            f"- Evaluation days: {len(evaluation_dates):,}",
            f"- Prediction rows: {len(predictions):,}",
            "- Forecast model: safe 7-day lag with training-history median fallback",
            "- Point-in-time rule: each day trains only on rows before that day.",
            "",
            "## Metrics",
            "",
            markdown_table(metrics),
            "",
            "## Sample predictions",
            "",
            markdown_table(predictions.head(20)),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Evaluation days: {len(evaluation_dates):,}")
    print(f"Prediction rows: {len(predictions):,}")
    print(metrics.to_string(index=False))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
