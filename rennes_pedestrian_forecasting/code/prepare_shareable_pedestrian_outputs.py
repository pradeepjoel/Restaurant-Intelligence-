"""
Create readable/shareable copies of the Rennes pedestrian forecasting outputs.

This script does not modify original pipeline files. It only writes cleaned,
readable copies under shareable_outputs/.

Run:
    python prepare_shareable_pedestrian_outputs.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "shareable_outputs"

VINTAGE_INPUT = BASE_DIR / "pedestrian_forecasting_vintage_dataset.csv"
FINAL_PREDICTIONS_INPUT = BASE_DIR / "pedestrian_final_evaluation_predictions.csv"
WALK_FORWARD_PREDICTIONS_INPUT = BASE_DIR / "pedestrian_walk_forward_predictions.csv"
MODEL_METRICS_INPUT = BASE_DIR / "pedestrian_model_metrics.csv"
CV_METRICS_INPUT = BASE_DIR / "pedestrian_walk_forward_cv_metrics.csv"
FINAL_METRICS_INPUT = BASE_DIR / "pedestrian_final_evaluation_metrics.csv"
RECOMMENDED_FEATURES_INPUT = BASE_DIR / "pedestrian_recommended_features.csv"
ELASTIC_NET_FEATURES_INPUT = BASE_DIR / "pedestrian_elastic_net_selected_features.csv"

READABLE_VINTAGE = OUTPUT_DIR / "final_pedestrian_vintage_dataset_readable.csv"
READABLE_PREDICTIONS = OUTPUT_DIR / "final_pedestrian_predictions_readable.csv"
READABLE_METRICS = OUTPUT_DIR / "final_pedestrian_model_metrics_readable.csv"
READABLE_FEATURES = OUTPUT_DIR / "final_selected_features_readable.csv"
DATA_DICTIONARY = OUTPUT_DIR / "final_data_dictionary.csv"
README = OUTPUT_DIR / "README_FINAL_OUTPUTS.md"
VALIDATION_REPORT = OUTPUT_DIR / "shareable_outputs_validation_report.md"

METADATA_COLUMNS = [
    "counter_id",
    "counter_name",
    "name",
    "city",
    "latitude",
    "longitude",
    "dt",
    "datetime",
    "hour",
    "hour_bucket",
    "split",
    "source_name",
    "available_at",
    "publication_delay_days",
]

TARGET_COLUMNS = ["pedestrian_count"]

SAFE_FEATURE_COLUMNS = [
    "pedestrian_lag_safe_7d",
    "pedestrian_lag_safe_14d",
    "pedestrian_rolling_safe_7d",
    "pedestrian_rolling_safe_28d",
]

CALENDAR_COLUMNS = [
    "year",
    "month",
    "day_of_week",
    "week_of_year",
    "is_weekend",
]

PREDICTION_COLUMN_ORDER = [
    "counter_id",
    "counter_name",
    "dt",
    "prediction_date",
    "hour_bucket",
    "split",
    "model_name",
    "actual",
    "prediction",
    "absolute_error",
    "percentage_error",
    "day_of_week",
    "month",
    "trained_rows_before_prediction",
]

METRIC_COLUMNS = ["MAE", "RMSE", "WAPE", "MAPE", "Bias"]


def existing_order(columns: list[str], preferred: list[str]) -> list[str]:
    return [column for column in preferred if column in columns]


def ordered_columns(df: pd.DataFrame) -> list[str]:
    preferred = (
        existing_order(df.columns.tolist(), METADATA_COLUMNS)
        + existing_order(df.columns.tolist(), TARGET_COLUMNS)
        + existing_order(df.columns.tolist(), SAFE_FEATURE_COLUMNS)
        + existing_order(df.columns.tolist(), CALENDAR_COLUMNS)
    )
    remaining = [column for column in df.columns if column not in preferred]
    return preferred + remaining


def sort_readable(df: pd.DataFrame) -> pd.DataFrame:
    sort_columns = [
        column
        for column in ["counter_name", "counter_id", "dt", "hour_bucket", "model_name"]
        if column in df.columns
    ]
    if sort_columns:
        return df.sort_values(sort_columns, na_position="last").reset_index(drop=True)
    return df.reset_index(drop=True)


def prepare_vintage() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(VINTAGE_INPUT, dtype={"counter_id": "string"})
    readable = source.loc[:, ordered_columns(source)].copy()
    readable = sort_readable(readable)
    readable.to_csv(READABLE_VINTAGE, index=False)
    return source, readable


def prediction_input_path() -> Path:
    if FINAL_PREDICTIONS_INPUT.exists():
        return FINAL_PREDICTIONS_INPUT
    if WALK_FORWARD_PREDICTIONS_INPUT.exists():
        return WALK_FORWARD_PREDICTIONS_INPUT
    raise FileNotFoundError("No prediction file found.")


def prepare_predictions() -> pd.DataFrame:
    path = prediction_input_path()
    raw = pd.read_csv(path, dtype={"counter_id": "string"})
    readable = raw.copy()

    if "actual" not in readable.columns:
        if "pedestrian_count" in readable.columns:
            readable["actual"] = readable["pedestrian_count"]
        elif "y_true" in readable.columns:
            readable["actual"] = readable["y_true"]

    if "prediction" not in readable.columns:
        for candidate in ["y_pred", "forecast", "predicted_count"]:
            if candidate in readable.columns:
                readable["prediction"] = readable[candidate]
                break

    if "model_name" not in readable.columns:
        if "model" in readable.columns:
            readable["model_name"] = readable["model"]
        elif "prediction_model" in readable.columns:
            readable["model_name"] = readable["prediction_model"]

    if "split" not in readable.columns:
        readable["split"] = "evaluation"

    readable["actual"] = pd.to_numeric(readable.get("actual"), errors="coerce")
    readable["prediction"] = pd.to_numeric(readable.get("prediction"), errors="coerce")
    if "absolute_error" not in readable.columns:
        readable["absolute_error"] = (readable["prediction"] - readable["actual"]).abs()
    if "percentage_error" not in readable.columns:
        non_zero = readable["actual"].abs() > 0
        readable["percentage_error"] = pd.NA
        readable.loc[non_zero, "percentage_error"] = (
            (readable.loc[non_zero, "prediction"] - readable.loc[non_zero, "actual"]).abs()
            / readable.loc[non_zero, "actual"].abs()
            * 100
        )

    numeric_round_columns = [
        column
        for column in ["actual", "prediction", "absolute_error", "percentage_error"]
        if column in readable.columns
    ]
    for column in numeric_round_columns:
        readable[column] = pd.to_numeric(readable[column], errors="coerce").round(2)

    clean_columns = existing_order(readable.columns.tolist(), PREDICTION_COLUMN_ORDER)
    readable = readable.loc[:, clean_columns]

    readable = sort_readable(readable)
    readable.to_csv(READABLE_PREDICTIONS, index=False)
    return readable


def get_metric_priority(row: pd.Series) -> int:
    """Rank metric rows so the most decision-useful evaluations appear first."""
    metric_source = str(row.get("metric_source", "")).lower()
    evaluation_window = str(row.get("evaluation_window", "")).lower()

    if evaluation_window == "evaluation_holdout":
        return 1
    if "final_evaluation" in metric_source or "final_production_style_evaluation" in metric_source:
        return 2
    if metric_source == "walk_forward_cv":
        return 3
    if evaluation_window == "validation_walk_forward_split":
        return 4
    return 9


def prepare_metrics() -> pd.DataFrame:
    frames = []
    sources = [
        ("baseline_and_holdout", MODEL_METRICS_INPUT),
        ("walk_forward_cv", CV_METRICS_INPUT),
        ("final_production_style_evaluation", FINAL_METRICS_INPUT),
    ]

    for source_name, path in sources:
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        frame["metric_source"] = source_name
        frames.append(frame)

    if not frames:
        raise FileNotFoundError("No metrics files found.")

    metrics = pd.concat(frames, ignore_index=True, sort=False)
    for column in ["MAE", "RMSE"]:
        if column in metrics.columns:
            metrics[column] = pd.to_numeric(metrics[column], errors="coerce").round(2)
    for column in ["WAPE", "MAPE", "Bias"]:
        if column in metrics.columns:
            metrics[column] = pd.to_numeric(metrics[column], errors="coerce").round(4)

    metrics["metric_priority"] = metrics.apply(get_metric_priority, axis=1)

    first_columns = ["metric_priority", "metric_source", "model", "evaluation_window", "fold", "rows", *METRIC_COLUMNS]
    first_columns = existing_order(metrics.columns.tolist(), first_columns)
    remaining = [column for column in metrics.columns if column not in first_columns]
    metrics = metrics.loc[:, first_columns + remaining]
    if "MAE" in metrics.columns:
        metrics = metrics.sort_values(["metric_priority", "MAE"], na_position="last").reset_index(drop=True)
    else:
        metrics = metrics.sort_values(["metric_priority", "metric_source"]).reset_index(drop=True)

    metrics_for_output = metrics.where(pd.notna(metrics), "")
    metrics_for_output.to_csv(READABLE_METRICS, index=False)
    return metrics


def feature_group(feature_name: str) -> str:
    name = feature_name.lower()
    if name in {"counter_id", "counter_name", "name", "city", "latitude", "longitude", "dt", "datetime", "hour", "hour_bucket", "source_name", "available_at", "publication_delay_days"}:
        return "metadata"
    if name == "pedestrian_count":
        return "target"
    if name.startswith("pedestrian_lag"):
        return "lag_feature"
    if name.startswith("pedestrian_rolling"):
        return "rolling_feature"
    if name in {"year", "month", "day_of_week", "week_of_year", "is_weekend"}:
        return "calendar"
    if name == "split":
        return "split"
    if name.startswith("live_") or "source_date" in name or "publication_delay_source" in name:
        return "metadata"
    if name:
        return "model_feature"
    return "unknown"


def prepare_features() -> pd.DataFrame:
    if RECOMMENDED_FEATURES_INPUT.exists():
        features = pd.read_csv(RECOMMENDED_FEATURES_INPUT)
        features["selected"] = (
            features.get("correlation_selected", False).astype(bool)
            | features.get("elastic_net_selected", False).astype(bool)
        )
        features["coefficient"] = pd.NA
        features["absolute_coefficient"] = pd.NA
        features["selection_method"] = "recommended_features"

        if ELASTIC_NET_FEATURES_INPUT.exists():
            elastic = pd.read_csv(ELASTIC_NET_FEATURES_INPUT)
            elastic_subset = elastic[
                ["feature_name", "coefficient", "absolute_coefficient", "selection_method"]
            ]
            features = features.drop(columns=["coefficient", "absolute_coefficient", "selection_method"])
            features = features.merge(elastic_subset, on="feature_name", how="left")
            features["selection_method"] = features["selection_method"].fillna("recommended_features")
    elif ELASTIC_NET_FEATURES_INPUT.exists():
        features = pd.read_csv(ELASTIC_NET_FEATURES_INPUT)
    else:
        raise FileNotFoundError("No feature selection input found.")

    if "selected" not in features.columns:
        features["selected"] = features.get("selected", False).astype(bool)
    features["feature_group"] = features["feature_name"].astype(str).map(feature_group)
    if "notes" not in features.columns:
        features["notes"] = ""

    first_columns = [
        "feature_name",
        "selected",
        "coefficient",
        "absolute_coefficient",
        "feature_group",
        "selection_method",
        "notes",
    ]
    first_columns = existing_order(features.columns.tolist(), first_columns)
    remaining = [column for column in features.columns if column not in first_columns]
    features = features.loc[:, first_columns + remaining]

    if "absolute_coefficient" in features.columns:
        features["absolute_coefficient"] = pd.to_numeric(features["absolute_coefficient"], errors="coerce")
        features = features.sort_values(
            ["selected", "absolute_coefficient"],
            ascending=[False, False],
            na_position="last",
        ).reset_index(drop=True)
    else:
        features = features.sort_values(["selected"], ascending=False).reset_index(drop=True)

    if "coefficient" in features.columns:
        features["coefficient"] = pd.to_numeric(features["coefficient"], errors="coerce").round(6)
    if "absolute_coefficient" in features.columns:
        features["absolute_coefficient"] = features["absolute_coefficient"].round(6)

    features.to_csv(READABLE_FEATURES, index=False)
    return features


def prepare_data_dictionary(readable: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total_rows = len(readable)

    for column in readable.columns:
        missing = int(readable[column].isna().sum())
        non_null = readable[column].dropna()
        example = non_null.iloc[0] if not non_null.empty else pd.NA
        rows.append(
            {
                "column_name": column,
                "inferred_type": str(readable[column].dtype),
                "missing_count": missing,
                "missing_percentage": round((missing / total_rows * 100) if total_rows else 0, 4),
                "example_value": example,
                "feature_group": feature_group(column),
            }
        )

    dictionary = pd.DataFrame(rows)
    dictionary.to_csv(DATA_DICTIONARY, index=False)
    return dictionary


def best_model_summary(metrics: pd.DataFrame) -> str:
    baseline = metrics[metrics["metric_source"].eq("baseline_and_holdout")].copy()
    if "evaluation_window" in baseline.columns:
        baseline = baseline[baseline["evaluation_window"].eq("evaluation_holdout")]
    if baseline.empty or "MAE" not in baseline.columns:
        return "Current best model: not available."
    best = baseline.sort_values("MAE").iloc[0]
    return (
        f"Current best learned model: `{best['model']}` "
        f"(MAE {best['MAE']:.2f}, RMSE {best['RMSE']:.2f}, "
        f"WAPE {best['WAPE']:.4f}, MAPE {best['MAPE']:.4f}, Bias {best['Bias']:.4f})."
    )


def write_readme(metrics: pd.DataFrame, prediction_path: Path) -> None:
    readme = "\n".join(
        [
            "# Final Shareable Rennes Pedestrian Forecasting Outputs",
            "",
            "## What This Project Is",
            "",
            "This project forecasts Rennes pedestrian counts using Eco-counter data. The target is pedestrian footfall by counter, date, and time-of-day bucket.",
            "",
            "## What The Model Forecasts",
            "",
            "- Target variable: `pedestrian_count`",
            "- Entity: `counter_id + hour_bucket`",
            "- Prediction time: previous day at 23:59",
            "- Forecast horizon: 1 day ahead",
            "",
            "## Point-In-Time / Vintage Logic",
            "",
            "Point-in-time means the model only uses information that would have been available at prediction time. This matters because pedestrian counts can be published after the day they describe. The pipeline checks live API freshness and uses publication delay to create safe lag and rolling features.",
            "",
            "Safe features include:",
            "",
            "- `pedestrian_lag_safe_7d`",
            "- `pedestrian_lag_safe_14d`",
            "- `pedestrian_rolling_safe_7d`",
            "- `pedestrian_rolling_safe_28d`",
            "",
            "## Files Included",
            "",
            "- `final_pedestrian_vintage_dataset_readable.csv`: main model dataset, reordered for readability.",
            "- `final_pedestrian_predictions_readable.csv`: cleaned prediction table with `actual`, `prediction`, `absolute_error`, and `percentage_error` columns.",
            "- `final_pedestrian_model_metrics_readable.csv`: combined metrics from baseline, CV, and final evaluation, sorted by evaluation importance.",
            "- `final_selected_features_readable.csv`: selected features and coefficients where available.",
            "- `final_data_dictionary.csv`: column-level dictionary for the readable dataset.",
            "- `shareable_outputs_validation_report.md`: validation checks proving rows/columns were preserved.",
            "",
            "## Which File To Share First",
            "",
            "Share `README_FINAL_OUTPUTS.md` first. Then share `final_pedestrian_vintage_dataset_readable.csv` and `final_pedestrian_model_metrics_readable.csv`.",
            "",
            "## Current Best Model",
            "",
            best_model_summary(metrics),
            "",
            "Final production-style predictions were read from:",
            "",
            f"- `{prediction_path.name}`",
            "",
            "## Current Limitations",
            "",
            "- The readable files are clean copies; they do not change model values.",
            "- The target table is still based on the local CSV snapshot, while live API freshness is used for publication delay.",
            "- Weather, holidays, events, and other external drivers are not yet included in the Rennes pedestrian table.",
            "- Final production-style evaluation currently includes safe baselines; efficient daily or weekly learned-model retraining is the next improvement.",
            "",
            "## Next Steps",
            "",
            "- Build the target table directly from the live Rennes API.",
            "- Add external demand drivers.",
            "- Add efficient scheduled learned-model retraining.",
            "- Add monitoring for freshness, drift, and forecast error.",
            "",
        ]
    )
    README.write_text(readme, encoding="utf-8")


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


def write_validation_report(source: pd.DataFrame, readable: pd.DataFrame, predictions: pd.DataFrame, metrics: pd.DataFrame, features: pd.DataFrame) -> None:
    duplicate_count = (
        int(readable.duplicated(["counter_id", "dt", "hour_bucket"]).sum())
        if {"counter_id", "dt", "hour_bucket"}.issubset(readable.columns)
        else -1
    )
    date_range = "n/a"
    if "dt" in readable.columns:
        parsed = pd.to_datetime(readable["dt"], errors="coerce")
        date_range = f"{parsed.min().date()} to {parsed.max().date()}"
    counters = (
        ", ".join(sorted(readable["counter_id"].dropna().astype(str).unique().tolist()))
        if "counter_id" in readable.columns
        else "n/a"
    )

    report = "\n".join(
        [
            "# Shareable Outputs Validation Report",
            "",
            "## Row And Column Preservation",
            "",
            f"- Input vintage rows: {len(source):,}",
            f"- Output readable rows: {len(readable):,}",
            f"- Input vintage columns: {len(source.columns):,}",
            f"- Output readable columns: {len(readable.columns):,}",
            f"- No rows dropped: {len(source) == len(readable)}",
            f"- No columns dropped: {set(source.columns) == set(readable.columns)}",
            "",
            "## Dataset Checks",
            "",
            f"- Date range: {date_range}",
            f"- Counters included: {counters}",
            f"- Duplicate `counter_id + dt + hour_bucket` rows: {duplicate_count}",
            "",
            "## Output Counts",
            "",
            f"- Prediction rows: {len(predictions):,}",
            f"- Metric rows: {len(metrics):,}",
            f"- Selected feature rows: {len(features):,}",
            "",
            "## First 20 Columns",
            "",
            ", ".join(readable.columns[:20]),
            "",
            "## Sample 10 Rows",
            "",
            markdown_table(readable.head(10), max_rows=10),
            "",
        ]
    )
    VALIDATION_REPORT.write_text(report, encoding="utf-8")


def run() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    source, readable = prepare_vintage()
    predictions = prepare_predictions()
    metrics = prepare_metrics()
    features = prepare_features()
    prepare_data_dictionary(readable)
    write_readme(metrics, prediction_input_path())
    write_validation_report(source, readable, predictions, metrics, features)

    created_files = [
        READABLE_VINTAGE,
        READABLE_PREDICTIONS,
        READABLE_METRICS,
        READABLE_FEATURES,
        DATA_DICTIONARY,
        README,
        VALIDATION_REPORT,
    ]

    print("Files created:")
    for path in created_files:
        print(f"- {path}")
    print(f"Final dataset rows/columns: {readable.shape[0]:,} / {readable.shape[1]:,}")
    print(f"Prediction rows: {len(predictions):,}")
    print(f"Metric rows: {len(metrics):,}")
    print(f"Selected feature rows: {len(features):,}")
    print(f"Recommended file to share first: {README}")


if __name__ == "__main__":
    run()
