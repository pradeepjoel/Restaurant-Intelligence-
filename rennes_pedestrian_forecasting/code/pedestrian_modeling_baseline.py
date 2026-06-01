"""
Train point-in-time-safe pedestrian forecasting baselines.

Models:
  - point-in-time-safe 7-day lag baseline,
  - point-in-time-safe 14-day lag baseline,
  - Random Forest if scikit-learn is available,
  - XGBoost if xgboost is available.

Run:
    python pedestrian_modeling_baseline.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rennes_pedestrian_utils import markdown_table, metric_summary

INPUT_CSV = Path("pedestrian_time_series_splits.csv")
RECOMMENDED_CSV = Path("pedestrian_recommended_features.csv")
METRICS_CSV = Path("pedestrian_model_metrics.csv")
REPORT_MD = Path("pedestrian_modeling_report.md")

TARGET = "pedestrian_count"


def feature_columns(data: pd.DataFrame) -> list[str]:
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
    return [
        column
        for column in numeric
        if column
        not in {
            TARGET,
            "latitude",
            "longitude",
        }
    ]


def validation_chunks(data: pd.DataFrame, n_splits: int = 5) -> list[pd.DatetimeIndex]:
    validation_dates = pd.DatetimeIndex(sorted(data.loc[data["split"].eq("validation"), "dt"].unique()))
    chunks = [chunk for chunk in np.array_split(validation_dates, n_splits) if len(chunk)]
    return chunks


def add_metric(rows: list[dict[str, Any]], model: str, window: str, actual: pd.Series, predicted: pd.Series) -> None:
    metrics = metric_summary(actual, predicted)
    rows.append({"model": model, "evaluation_window": window, **metrics})


def fit_predict_random_forest(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.Series | None:
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
    except Exception:
        return None

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "random_forest",
                RandomForestRegressor(
                    n_estimators=60,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train[features], train[TARGET])
    return pd.Series(model.predict(test[features]), index=test.index)


def fit_predict_xgboost(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> pd.Series | None:
    try:
        from xgboost import XGBRegressor
    except Exception:
        return None

    model = XGBRegressor(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2,
    )
    model.fit(train[features], train[TARGET])
    return pd.Series(model.predict(test[features]), index=test.index)


def evaluate_window(
    data: pd.DataFrame,
    test: pd.DataFrame,
    train: pd.DataFrame,
    features: list[str],
    window_name: str,
    metric_rows: list[dict[str, Any]],
) -> None:
    add_metric(
        metric_rows,
        "lag_safe_7d_baseline",
        window_name,
        test[TARGET],
        test["pedestrian_lag_safe_7d"],
    )
    add_metric(
        metric_rows,
        "lag_safe_14d_baseline",
        window_name,
        test[TARGET],
        test["pedestrian_lag_safe_14d"],
    )

    rf_pred = fit_predict_random_forest(train, test, features)
    if rf_pred is not None:
        add_metric(metric_rows, "random_forest", window_name, test[TARGET], rf_pred)

    xgb_pred = fit_predict_xgboost(train, test, features)
    if xgb_pred is not None:
        add_metric(metric_rows, "xgboost", window_name, test[TARGET], xgb_pred)


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run create_pedestrian_time_series_splits.py first.")

    data = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
    data = data.dropna(subset=["dt", TARGET]).copy()
    features = feature_columns(data)

    metric_rows: list[dict[str, Any]] = []
    chunks = validation_chunks(data, n_splits=5)

    for index, chunk in enumerate(chunks, start=1):
        chunk_start = pd.Timestamp(chunk.min())
        test = data[data["dt"].isin(chunk)].copy()
        train = data[data["dt"] < chunk_start].copy()
        if train.empty or test.empty:
            continue
        evaluate_window(
            data,
            test,
            train,
            features,
            f"validation_walk_forward_split_{index}",
            metric_rows,
        )

    evaluation = data[data["split"].eq("evaluation")].copy()
    if not evaluation.empty:
        evaluation_start = evaluation["dt"].min()
        train_before_eval = data[data["dt"] < evaluation_start].copy()
        evaluate_window(
            data,
            evaluation,
            train_before_eval,
            features,
            "evaluation_holdout",
            metric_rows,
        )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(METRICS_CSV, index=False)

    report = "\n".join(
        [
            "# Pedestrian modeling baseline report",
            "",
            f"- Input rows: {len(data):,}",
            f"- Candidate features used: {len(features):,}",
            f"- Validation walk-forward splits requested: 5",
            f"- Validation chunks evaluated: {len(chunks):,}",
            "",
            "Models are evaluated chronologically. No random split is used.",
            "",
            "Unsafe short actual-count lags are not evaluated. The baseline models use only the safe lag columns generated by `build_pedestrian_vintage_features.py`.",
            "",
            "## Metrics",
            "",
            markdown_table(metrics, max_rows=50),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Rows: {len(data):,}")
    print(f"Features: {len(features):,}")
    print("Metrics:")
    print(metrics.to_string(index=False))
    print(f"Wrote {METRICS_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
