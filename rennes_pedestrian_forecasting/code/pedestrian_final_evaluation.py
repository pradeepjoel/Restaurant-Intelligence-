"""
Final production-style evaluation on the evaluation split.

For each evaluation day:
  - train using only rows before that day,
  - predict that day,
  - store predictions and metrics.

Run:
    python pedestrian_final_evaluation.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from rennes_pedestrian_utils import markdown_table, metric_summary

INPUT_CSV = Path("pedestrian_time_series_splits.csv")
RECOMMENDED_CSV = Path("pedestrian_recommended_features.csv")
PREDICTIONS_CSV = Path("pedestrian_final_evaluation_predictions.csv")
METRICS_CSV = Path("pedestrian_final_evaluation_metrics.csv")
REPORT_MD = Path("pedestrian_final_evaluation_report.md")

TARGET = "pedestrian_count"


def selected_features(data: pd.DataFrame) -> list[str]:
    if RECOMMENDED_CSV.exists():
        recommended = pd.read_csv(RECOMMENDED_CSV)
        selected = recommended[
            recommended["correlation_selected"].astype(bool)
            | recommended["elastic_net_selected"].astype(bool)
        ]["feature_name"].tolist()
        selected = [feature for feature in selected if feature in data.columns]
        if selected:
            return selected

    numeric = data.select_dtypes(include=["number", "bool"]).columns.tolist()
    return [column for column in numeric if column != TARGET]


def add_prediction_frame(
    frames: list[pd.DataFrame],
    test: pd.DataFrame,
    model_name: str,
    prediction: pd.Series,
    train_rows: int,
    prediction_date: pd.Timestamp,
) -> None:
    output = test[
        [
            "counter_id",
            "counter_name",
            "dt",
            "hour_bucket",
            "day_of_week",
            "month",
            TARGET,
        ]
    ].copy()
    output["model"] = model_name
    output["prediction"] = prediction
    output["error"] = output["prediction"] - output[TARGET]
    output["absolute_error"] = output["error"].abs()
    output["trained_rows_before_prediction"] = train_rows
    output["prediction_date"] = prediction_date.date()
    frames.append(output)


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run create_pedestrian_time_series_splits.py first.")

    data = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
    data = data.dropna(subset=["dt", TARGET]).copy()
    features = selected_features(data)
    evaluation_dates = sorted(data.loc[data["split"].eq("evaluation"), "dt"].unique())

    prediction_frames: list[pd.DataFrame] = []

    for evaluation_date in evaluation_dates:
        evaluation_date = pd.Timestamp(evaluation_date)
        train = data[data["dt"] < evaluation_date].copy()
        test = data[data["dt"].eq(evaluation_date)].copy()
        if train.empty or test.empty:
            continue

        median_by_group = (
            train.groupby(["counter_id", "hour_bucket"])[TARGET]
            .median()
            .rename("training_group_median")
            .reset_index()
        )
        test = test.merge(median_by_group, on=["counter_id", "hour_bucket"], how="left")
        lag_prediction = test["pedestrian_lag_safe_7d"].fillna(test["training_group_median"])
        add_prediction_frame(
            prediction_frames,
            test,
            "lag_safe_7d_with_training_median_fallback",
            lag_prediction,
            len(train),
            evaluation_date,
        )

        add_prediction_frame(
            prediction_frames,
            test,
            "historical_group_median_daily_retrain",
            test["training_group_median"],
            len(train),
            evaluation_date,
        )

    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    if not predictions.empty:
        predictions["dt"] = pd.to_datetime(predictions["dt"]).dt.date.astype("string")
    predictions.to_csv(PREDICTIONS_CSV, index=False)

    metric_rows: list[dict[str, Any]] = []
    for model_name, group in predictions.groupby("model"):
        metric_rows.append({"model": model_name, **metric_summary(group[TARGET], group["prediction"])})
    metrics = pd.DataFrame(metric_rows).sort_values("MAE")
    metrics.to_csv(METRICS_CSV, index=False)

    report = "\n".join(
        [
            "# Pedestrian final evaluation report",
            "",
            f"- Evaluation days: {len(evaluation_dates):,}",
            f"- Prediction rows: {len(predictions):,}",
            f"- Candidate features: {len(features):,}",
            "- Evaluation protocol: each day trains only on rows before that day.",
            "- Final daily models: safe 7-day lag with median fallback, plus historical counter/hour-bucket median retrained each day.",
            "- Random Forest remains the current best learned model from validation/baseline testing, but daily refitting it for every evaluation day is intentionally not done in this quick protocol artifact.",
            "",
            "## Metrics",
            "",
            markdown_table(metrics, max_rows=20),
            "",
            "## Sample Predictions",
            "",
            markdown_table(predictions.head(20), max_rows=20),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(metrics.to_string(index=False))
    print(f"Wrote {PREDICTIONS_CSV}")
    print(f"Wrote {METRICS_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
