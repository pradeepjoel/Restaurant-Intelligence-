"""
Analyze final evaluation errors by useful business slices.

Run:
    python pedestrian_error_analysis.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rennes_pedestrian_utils import markdown_table, metric_summary

PREDICTIONS_CSV = Path("pedestrian_final_evaluation_predictions.csv")
METRICS_CSV = Path("pedestrian_final_evaluation_metrics.csv")
OUTPUT_CSV = Path("pedestrian_error_analysis.csv")
REPORT_MD = Path("pedestrian_error_analysis_report.md")

TARGET = "pedestrian_count"


def best_model_name() -> str:
    if METRICS_CSV.exists():
        metrics = pd.read_csv(METRICS_CSV)
        if not metrics.empty and "MAE" in metrics.columns:
            return str(metrics.sort_values("MAE").iloc[0]["model"])
    return "random_forest_daily_retrain"


def segment_metrics(data: pd.DataFrame, segment_type: str, column: str) -> pd.DataFrame:
    rows = []
    for value, group in data.groupby(column, dropna=False):
        rows.append(
            {
                "segment_type": segment_type,
                "segment_value": value,
                **metric_summary(group[TARGET], group["prediction"]),
            }
        )
    return pd.DataFrame(rows)


def run() -> None:
    if not PREDICTIONS_CSV.exists():
        raise FileNotFoundError(f"{PREDICTIONS_CSV} not found. Run pedestrian_final_evaluation.py first.")

    predictions = pd.read_csv(PREDICTIONS_CSV, dtype={"counter_id": "string"})
    model_name = best_model_name()
    data = predictions[predictions["model"].eq(model_name)].copy()
    if data.empty:
        raise ValueError(f"No predictions found for model `{model_name}`.")

    median_demand = data[TARGET].median()
    data["demand_segment"] = data[TARGET].apply(
        lambda value: "high_demand" if value >= median_demand else "low_demand"
    )

    analyses = [
        segment_metrics(data, "counter_id", "counter_id"),
        segment_metrics(data, "hour_bucket", "hour_bucket"),
    ]
    if "day_of_week" in data.columns:
        analyses.append(segment_metrics(data, "day_of_week", "day_of_week"))
    if "month" in data.columns:
        analyses.append(segment_metrics(data, "month", "month"))
    analyses.append(segment_metrics(data, "demand_segment", "demand_segment"))

    output = pd.concat(analyses, ignore_index=True)
    output = output.sort_values(["segment_type", "MAE"], ascending=[True, False])
    output.to_csv(OUTPUT_CSV, index=False)

    report = "\n".join(
        [
            "# Pedestrian error analysis report",
            "",
            f"- Model analyzed: `{model_name}`",
            f"- Prediction rows analyzed: {len(data):,}",
            f"- Median demand threshold: {median_demand:,.2f}",
            "",
            "## Highest MAE Segments",
            "",
            markdown_table(output.sort_values("MAE", ascending=False).head(20), max_rows=20),
            "",
            "## Segment Analysis",
            "",
            markdown_table(output, max_rows=100),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Model analyzed: {model_name}")
    print(output.sort_values("MAE", ascending=False).head(20).to_string(index=False))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
