"""
Walk-forward cross-validation inside the validation period.

Each fold:
  - trains on rows before the validation fold,
  - selects features using training rows only,
  - fits preprocessing on training rows only,
  - predicts the next validation block.

Run:
    python pedestrian_walk_forward_cv.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pedestrian_feature_selection_pipeline import correlation_pairs, numeric_candidates
from rennes_pedestrian_utils import markdown_table, metric_summary

INPUT_CSV = Path("pedestrian_time_series_splits.csv")
OUTPUT_CSV = Path("pedestrian_walk_forward_cv_metrics.csv")
REPORT_MD = Path("pedestrian_walk_forward_cv_report.md")

TARGET = "pedestrian_count"
FOLDS = 5


def select_features_from_training(train: pd.DataFrame) -> tuple[list[str], int]:
    numeric = numeric_candidates(train)
    if numeric.empty:
        return [], 0

    pearson = correlation_pairs(numeric, method="pearson")
    spearman = correlation_pairs(numeric, method="spearman")
    redundant = set(pearson["suggested_drop_feature"].dropna().tolist())
    redundant.update(spearman["suggested_drop_feature"].dropna().tolist())
    selected = [feature for feature in numeric.columns if feature not in redundant]
    return selected or numeric.columns.tolist(), len(redundant)


def fit_predict_random_forest(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> pd.Series | None:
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
                "model",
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
    return pd.Series(model.predict(valid[features]), index=valid.index)


def fit_predict_xgboost(train: pd.DataFrame, valid: pd.DataFrame, features: list[str]) -> pd.Series | None:
    try:
        from sklearn.impute import SimpleImputer
        from xgboost import XGBRegressor
    except Exception:
        return None

    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(train[features])
    x_valid = imputer.transform(valid[features])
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
    model.fit(x_train, train[TARGET])
    return pd.Series(model.predict(x_valid), index=valid.index)


def metric_row(
    fold: int,
    model_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    predicted: pd.Series,
    selected_feature_count: int,
    redundant_feature_count: int,
) -> dict[str, Any]:
    metrics = metric_summary(valid[TARGET], predicted)
    return {
        "fold": fold,
        "model": model_name,
        "train_start": train["dt"].min().date(),
        "train_end": train["dt"].max().date(),
        "validation_start": valid["dt"].min().date(),
        "validation_end": valid["dt"].max().date(),
        "train_rows": len(train),
        "validation_rows": len(valid),
        "selected_feature_count": selected_feature_count,
        "redundant_feature_count": redundant_feature_count,
        **metrics,
    }


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run create_pedestrian_time_series_splits.py first.")

    data = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    data["dt"] = pd.to_datetime(data["dt"], errors="coerce")
    data = data.dropna(subset=["dt", TARGET]).copy()

    validation_dates = pd.DatetimeIndex(sorted(data.loc[data["split"].eq("validation"), "dt"].unique()))
    folds = [pd.DatetimeIndex(chunk) for chunk in np.array_split(validation_dates, FOLDS) if len(chunk)]
    metric_rows: list[dict[str, Any]] = []

    for fold_number, fold_dates in enumerate(folds, start=1):
        fold_start = pd.Timestamp(fold_dates.min())
        train = data[data["dt"] < fold_start].copy()
        valid = data[data["dt"].isin(fold_dates)].copy()
        if train.empty or valid.empty:
            continue

        features, redundant_count = select_features_from_training(train)
        if not features:
            continue

        metric_rows.append(
            metric_row(
                fold_number,
                "lag_safe_7d_baseline",
                train,
                valid,
                valid["pedestrian_lag_safe_7d"],
                len(features),
                redundant_count,
            )
        )

        rf_pred = fit_predict_random_forest(train, valid, features)
        if rf_pred is not None:
            metric_rows.append(
                metric_row(
                    fold_number,
                    "random_forest",
                    train,
                    valid,
                    rf_pred,
                    len(features),
                    redundant_count,
                )
            )

        xgb_pred = fit_predict_xgboost(train, valid, features)
        if xgb_pred is not None:
            metric_rows.append(
                metric_row(
                    fold_number,
                    "xgboost",
                    train,
                    valid,
                    xgb_pred,
                    len(features),
                    redundant_count,
                )
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_CSV, index=False)

    model_summary = (
        metrics.groupby("model")[["MAE", "RMSE", "WAPE", "MAPE", "Bias"]]
        .mean()
        .reset_index()
        if not metrics.empty
        else pd.DataFrame()
    )
    report = "\n".join(
        [
            "# Pedestrian walk-forward CV report",
            "",
            f"- Input rows: {len(data):,}",
            f"- Validation folds: {len(folds):,}",
            "- Strategy: expanding window inside validation period",
            "- Feature selection and preprocessing are fit inside each fold using training rows only.",
            "",
            "## Average Metrics By Model",
            "",
            markdown_table(model_summary, max_rows=20),
            "",
            "## Fold Metrics",
            "",
            markdown_table(metrics, max_rows=100),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(model_summary.to_string(index=False))
    print(f"Wrote {OUTPUT_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
