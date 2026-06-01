"""
Deep validation for the final shareable Rennes pedestrian forecasting outputs.

This script only reads shareable files and writes a validation report. It does
not modify the shareable CSV values or any original pipeline files.

Run:
    python validate_shareable_outputs.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SHAREABLE_DIR = BASE_DIR / "shareable_outputs"

README = SHAREABLE_DIR / "README_FINAL_OUTPUTS.md"
DATASET = SHAREABLE_DIR / "final_pedestrian_vintage_dataset_readable.csv"
PREDICTIONS = SHAREABLE_DIR / "final_pedestrian_predictions_readable.csv"
METRICS = SHAREABLE_DIR / "final_pedestrian_model_metrics_readable.csv"
FEATURES = SHAREABLE_DIR / "final_selected_features_readable.csv"
DICTIONARY = SHAREABLE_DIR / "final_data_dictionary.csv"
VALIDATION_REPORT = SHAREABLE_DIR / "shareable_outputs_validation_report.md"
DEEP_REPORT = SHAREABLE_DIR / "shareable_outputs_deep_validation_report.md"

EXPECTED_FILES = [
    README,
    DATASET,
    PREDICTIONS,
    METRICS,
    FEATURES,
    DICTIONARY,
    VALIDATION_REPORT,
]

REQUIRED_DATASET_COLUMNS = ["counter_id", "dt", "hour_bucket", "pedestrian_count"]
SAFE_LAG_COLUMNS = [
    "pedestrian_lag_safe_7d",
    "pedestrian_lag_safe_14d",
    "pedestrian_rolling_safe_7d",
    "pedestrian_rolling_safe_28d",
]
UNSAFE_LAG_COLUMNS = [
    "pedestrian_lag_1d",
    "pedestrian_lag_2d",
    "pedestrian_lag_3d",
    "pedestrian_lag_7d",
    "pedestrian_rolling_7d",
    "pedestrian_rolling_28d",
]
PREDICTION_REQUIRED_COLUMNS = ["counter_id", "dt", "hour_bucket"]
ACTUAL_CANDIDATES = ["actual", "y_true", "pedestrian_count"]
PREDICTION_CANDIDATES = ["prediction", "y_pred", "forecast", "predicted_count"]
METRIC_COLUMNS = ["MAE", "RMSE", "WAPE", "MAPE", "Bias"]
DICTIONARY_COLUMNS = [
    "column_name",
    "inferred_type",
    "missing_count",
    "missing_percentage",
    "example_value",
    "feature_group",
]
README_PHRASES = [
    "point-in-time",
    "vintage",
    "pedestrian_count",
    "forecast horizon",
    "publication delay",
    "best model",
    "limitations",
    "next steps",
]


@dataclass
class Check:
    section: str
    check: str
    status: str
    details: str


class Validator:
    def __init__(self) -> None:
        self.checks: list[Check] = []
        self.dataset: pd.DataFrame | None = None
        self.predictions: pd.DataFrame | None = None
        self.metrics: pd.DataFrame | None = None
        self.features: pd.DataFrame | None = None
        self.dictionary: pd.DataFrame | None = None
        self.best_model_text = "n/a"
        self.prediction_metric_text = "n/a"

    def add(self, section: str, check: str, status: str, details: str) -> None:
        self.checks.append(Check(section, check, status, details))

    def pass_if(self, section: str, check: str, condition: bool, details: str, fail_status: str = "FAIL") -> None:
        self.add(section, check, "PASS" if condition else fail_status, details)

    def validate_files(self) -> None:
        for path in EXPECTED_FILES:
            self.pass_if(
                "file_existence",
                f"{path.name} exists",
                path.exists(),
                str(path),
            )

    def load_csv(self, path: Path, section: str) -> pd.DataFrame | None:
        if not path.exists():
            self.add(section, f"load {path.name}", "FAIL", "File is missing.")
            return None
        try:
            return pd.read_csv(path, dtype={"counter_id": "string"})
        except Exception as exc:
            self.add(section, f"load {path.name}", "FAIL", f"{type(exc).__name__}: {exc}")
            return None

    def validate_dataset(self) -> None:
        dataset = self.load_csv(DATASET, "dataset")
        self.dataset = dataset
        if dataset is None:
            return

        self.pass_if("dataset", "row count is 43,559", len(dataset) == 43559, f"rows={len(dataset):,}")
        self.pass_if("dataset", "column count is 24", len(dataset.columns) == 24, f"columns={len(dataset.columns):,}")

        duplicate_count = (
            int(dataset.duplicated(["counter_id", "dt", "hour_bucket"]).sum())
            if {"counter_id", "dt", "hour_bucket"}.issubset(dataset.columns)
            else -1
        )
        self.pass_if(
            "dataset",
            "no duplicate counter_id + dt + hour_bucket",
            duplicate_count == 0,
            f"duplicates={duplicate_count}",
        )

        for column in REQUIRED_DATASET_COLUMNS:
            self.pass_if("dataset", f"{column} exists", column in dataset.columns, f"columns include {column}")

        for column in SAFE_LAG_COLUMNS:
            self.pass_if("dataset", f"safe feature {column} exists", column in dataset.columns, f"{column} in columns")

        unsafe_present = [column for column in UNSAFE_LAG_COLUMNS if column in dataset.columns]
        self.pass_if(
            "dataset",
            "unsafe old lag columns absent",
            not unsafe_present,
            f"present={unsafe_present or 'none'}",
        )

        order = {column: index for index, column in enumerate(dataset.columns)}
        metadata_before_target = all(
            order.get(column, 10**9) < order.get("pedestrian_count", -1)
            for column in ["counter_id", "counter_name", "dt", "hour_bucket"]
            if column in order
        )
        feature_after_target = all(
            order.get(column, -1) > order.get("pedestrian_count", 10**9)
            for column in SAFE_LAG_COLUMNS
            if column in order
        )
        self.pass_if(
            "dataset",
            "metadata appears before target/features",
            metadata_before_target and feature_after_target,
            f"first 12 columns={list(dataset.columns[:12])}",
            fail_status="WARNING",
        )

        parsed_dt = pd.to_datetime(dataset["dt"], errors="coerce") if "dt" in dataset.columns else pd.Series(dtype="datetime64[ns]")
        date_range = (
            f"{parsed_dt.min().date()} to {parsed_dt.max().date()}"
            if not parsed_dt.empty and parsed_dt.notna().any()
            else "n/a"
        )
        counters = (
            ", ".join(sorted(dataset["counter_id"].dropna().astype(str).unique().tolist()))
            if "counter_id" in dataset.columns
            else "n/a"
        )
        missing_summary = dataset.isna().sum().sort_values(ascending=False).head(15)
        self.add("dataset", "date range", "PASS", date_range)
        self.add("dataset", "counters included", "PASS", counters)
        self.add("dataset", "missing value summary top 15", "PASS", missing_summary.to_dict().__repr__())

    def detect_column(self, frame: pd.DataFrame, candidates: list[str]) -> str | None:
        for column in candidates:
            if column in frame.columns:
                return column
        return None

    def validate_predictions(self) -> None:
        predictions = self.load_csv(PREDICTIONS, "predictions")
        self.predictions = predictions
        if predictions is None:
            return

        self.pass_if("predictions", "row count is 16,544", len(predictions) == 16544, f"rows={len(predictions):,}")
        for column in PREDICTION_REQUIRED_COLUMNS:
            self.pass_if("predictions", f"{column} exists", column in predictions.columns, f"{column} in columns")

        actual_col = self.detect_column(predictions, ACTUAL_CANDIDATES)
        pred_col = self.detect_column(predictions, PREDICTION_CANDIDATES)
        self.pass_if("predictions", "actual column detected", actual_col is not None, f"actual_column={actual_col}")
        self.pass_if("predictions", "prediction column detected", pred_col is not None, f"prediction_column={pred_col}")
        self.pass_if("predictions", "absolute_error exists or can be recomputed", actual_col is not None and pred_col is not None, "absolute_error check")
        self.pass_if("predictions", "percentage_error exists or can be recomputed", actual_col is not None and pred_col is not None, "percentage_error check")

        if actual_col and pred_col:
            actual = pd.to_numeric(predictions[actual_col], errors="coerce")
            predicted = pd.to_numeric(predictions[pred_col], errors="coerce")
            valid = actual.notna() & predicted.notna()
            errors = predicted[valid] - actual[valid]
            mae = float(errors.abs().mean()) if valid.any() else np.nan
            rmse = float(np.sqrt((errors**2).mean())) if valid.any() else np.nan
            self.prediction_metric_text = f"MAE={mae:.2f}, RMSE={rmse:.2f}"
            self.add("predictions", "recomputed MAE/RMSE", "PASS", self.prediction_metric_text)

        parsed_dt = pd.to_datetime(predictions["dt"], errors="coerce") if "dt" in predictions.columns else pd.Series(dtype="datetime64[ns]")
        date_range = (
            f"{parsed_dt.min().date()} to {parsed_dt.max().date()}"
            if not parsed_dt.empty and parsed_dt.notna().any()
            else "n/a"
        )
        self.add("predictions", "prediction date range", "PASS", date_range)

    def validate_metrics(self) -> None:
        metrics = self.load_csv(METRICS, "metrics")
        self.metrics = metrics
        if metrics is None:
            return

        self.pass_if("metrics", "row count is 41", len(metrics) == 41, f"rows={len(metrics):,}")
        for column in METRIC_COLUMNS:
            self.pass_if("metrics", f"{column} exists", column in metrics.columns, f"{column} in columns")

        if "MAE" in metrics.columns and "model" in metrics.columns:
            metrics["MAE"] = pd.to_numeric(metrics["MAE"], errors="coerce")
            best = metrics.sort_values("MAE", na_position="last").iloc[0]
            self.best_model_text = f"{best['model']} from {best.get('metric_source', 'unknown')} with MAE={best['MAE']:.2f}"
            self.add("metrics", "best model by lowest MAE", "PASS", self.best_model_text)
            top10 = metrics.sort_values("MAE", na_position="last").head(10)
            self.add("metrics", "top 10 metrics by MAE", "PASS", top10.to_string(index=False))

    def validate_features(self) -> None:
        features = self.load_csv(FEATURES, "selected_features")
        self.features = features
        if features is None:
            return

        self.pass_if("selected_features", "row count is 11", len(features) == 11, f"rows={len(features):,}")
        self.pass_if("selected_features", "feature_name exists", "feature_name" in features.columns, "feature_name in columns")
        self.pass_if(
            "selected_features",
            "selected column available",
            "selected" in features.columns,
            "selected in columns",
            fail_status="WARNING",
        )
        self.pass_if(
            "selected_features",
            "coefficient column available",
            "coefficient" in features.columns,
            "coefficient in columns",
            fail_status="WARNING",
        )
        if "feature_name" in features.columns:
            empty_count = int(features["feature_name"].isna().sum() + features["feature_name"].astype(str).str.strip().eq("").sum())
            selected_list = features.loc[
                features.get("selected", pd.Series([True] * len(features))).astype(bool),
                "feature_name",
            ].tolist()
            self.pass_if("selected_features", "no empty feature names", empty_count == 0, f"empty_feature_names={empty_count}")
            self.add("selected_features", "selected feature list", "PASS", ", ".join(selected_list))

    def validate_dictionary(self) -> None:
        dictionary = self.load_csv(DICTIONARY, "data_dictionary")
        self.dictionary = dictionary
        if dictionary is None:
            return

        for column in DICTIONARY_COLUMNS:
            self.pass_if("data_dictionary", f"{column} exists", column in dictionary.columns, f"{column} in columns")

        if self.dataset is not None and "column_name" in dictionary.columns:
            dataset_columns = set(self.dataset.columns)
            dictionary_columns = set(dictionary["column_name"].astype(str))
            missing = sorted(dataset_columns - dictionary_columns)
            self.pass_if(
                "data_dictionary",
                "all dataset columns appear in dictionary",
                not missing,
                f"missing={missing or 'none'}",
            )

        if "feature_group" in dictionary.columns:
            group_counts = dictionary["feature_group"].value_counts().reset_index()
            group_counts.columns = ["feature_group", "count"]
            self.add("data_dictionary", "feature group counts", "PASS", group_counts.to_string(index=False))

    def validate_readme(self) -> None:
        if not README.exists():
            self.add("readme", "README exists", "FAIL", str(README))
            return

        text = README.read_text(encoding="utf-8")
        self.pass_if("readme", "README is not empty", bool(text.strip()), f"length={len(text)}")
        lower_text = text.lower()
        for phrase in README_PHRASES:
            self.pass_if(
                "readme",
                f"mentions {phrase}",
                phrase.lower() in lower_text,
                f"phrase={phrase}",
                fail_status="WARNING",
            )

    def report_frame(self) -> pd.DataFrame:
        return pd.DataFrame([check.__dict__ for check in self.checks])

    def status_summary(self) -> pd.DataFrame:
        frame = self.report_frame()
        return frame["status"].value_counts().rename_axis("status").reset_index(name="count")

    def write_report(self) -> None:
        checks = self.report_frame()
        summary = self.status_summary()

        report = "\n".join(
            [
                "# Shareable Outputs Deep Validation Report",
                "",
                "## PASS / WARNING / FAIL Summary",
                "",
                markdown_table(summary),
                "",
                "## File Existence Status",
                "",
                markdown_table(checks[checks["section"].eq("file_existence")], max_rows=30),
                "",
                "## Dataset Validation",
                "",
                markdown_table(checks[checks["section"].eq("dataset")], max_rows=60),
                "",
                "## Prediction Validation",
                "",
                markdown_table(checks[checks["section"].eq("predictions")], max_rows=40),
                "",
                "## Metrics Validation",
                "",
                markdown_table(checks[checks["section"].eq("metrics")], max_rows=40),
                "",
                "## Selected Features Validation",
                "",
                markdown_table(checks[checks["section"].eq("selected_features")], max_rows=40),
                "",
                "## Data Dictionary Validation",
                "",
                markdown_table(checks[checks["section"].eq("data_dictionary")], max_rows=40),
                "",
                "## README Validation",
                "",
                markdown_table(checks[checks["section"].eq("readme")], max_rows=40),
                "",
                "## Recommended File To Share First",
                "",
                "`shareable_outputs/README_FINAL_OUTPUTS.md`",
                "",
                "## Warnings",
                "",
                markdown_table(checks[checks["status"].eq("WARNING")], max_rows=50),
                "",
                "## Recommendation",
                "",
                "Ready to share." if not checks["status"].eq("FAIL").any() else "Fix issues before sharing.",
                "",
            ]
        )
        DEEP_REPORT.write_text(report, encoding="utf-8")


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


def run() -> None:
    validator = Validator()
    validator.validate_files()
    validator.validate_dataset()
    validator.validate_predictions()
    validator.validate_metrics()
    validator.validate_features()
    validator.validate_dictionary()
    validator.validate_readme()
    validator.write_report()

    checks = validator.report_frame()
    pass_count = int(checks["status"].eq("PASS").sum())
    warning_count = int(checks["status"].eq("WARNING").sum())
    fail_count = int(checks["status"].eq("FAIL").sum())
    recommendation = "Ready to share" if fail_count == 0 else "Fix issues before sharing"

    print(f"Total checks: {len(checks):,}")
    print(f"PASS: {pass_count:,}")
    print(f"WARNING: {warning_count:,}")
    print(f"FAIL: {fail_count:,}")
    print(f"Best model by MAE: {validator.best_model_text}")
    print(f"Prediction recomputed metrics: {validator.prediction_metric_text}")
    print(f"Final recommendation: {recommendation}")
    print(f"Wrote {DEEP_REPORT}")


if __name__ == "__main__":
    run()
