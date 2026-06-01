"""
Feature selection for the Rennes pedestrian forecasting table.

Uses training rows only for selection. Elastic Net runs with Optuna when Optuna
is installed; otherwise it uses a small deterministic Elastic Net grid fallback
and reports that Optuna was unavailable.

Run:
    python pedestrian_feature_selection_pipeline.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rennes_pedestrian_utils import markdown_table, metric_summary

INPUT_CSV = Path("pedestrian_time_series_splits.csv")
PEARSON_CSV = Path("pedestrian_high_correlation_pairs.csv")
SPEARMAN_CSV = Path("pedestrian_spearman_correlation_pairs.csv")
ELASTIC_SELECTED_CSV = Path("pedestrian_elastic_net_selected_features.csv")
RECOMMENDED_CSV = Path("pedestrian_recommended_features.csv")
REPORT_MD = Path("pedestrian_feature_selection_report.md")

TARGET = "pedestrian_count"
CORRELATION_THRESHOLD = 0.95
DROP_COLUMNS = {
    "counter_id",
    "counter_name",
    "dt",
    "source_name",
    "split",
    "split_created_rule",
    "latest_source_date_available_for_features",
    TARGET,
}


def numeric_candidates(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=["number", "bool"]).copy()
    numeric = numeric.drop(columns=[c for c in DROP_COLUMNS if c in numeric.columns], errors="ignore")
    nunique = numeric.nunique(dropna=True)
    numeric = numeric.drop(columns=nunique[nunique <= 1].index.tolist(), errors="ignore")
    return numeric


def choose_drop(feature_1: str, feature_2: str, data: pd.DataFrame) -> tuple[str, str]:
    missing_1 = data[feature_1].isna().mean()
    missing_2 = data[feature_2].isna().mean()
    if missing_1 != missing_2:
        drop = feature_1 if missing_1 > missing_2 else feature_2
        return drop, "Dropped feature with more missing values."

    if "rolling" in feature_1 and "lag" in feature_2:
        return feature_1, "Kept simpler lag feature over rolling feature."
    if "rolling" in feature_2 and "lag" in feature_1:
        return feature_2, "Kept simpler lag feature over rolling feature."

    return feature_2, "Dropped second feature after equal missingness."


def correlation_pairs(data: pd.DataFrame, method: str) -> pd.DataFrame:
    if data.shape[1] < 2:
        return pd.DataFrame(
            columns=["feature_1", "feature_2", "correlation", "suggested_drop_feature", "reason"]
        )

    corr = data.corr(method=method, min_periods=2)
    rows: list[dict[str, Any]] = []
    columns = list(corr.columns)
    for i, feature_1 in enumerate(columns):
        for feature_2 in columns[i + 1 :]:
            value = corr.loc[feature_1, feature_2]
            if pd.isna(value) or abs(value) < CORRELATION_THRESHOLD:
                continue
            drop, reason = choose_drop(feature_1, feature_2, data)
            rows.append(
                {
                    "feature_1": feature_1,
                    "feature_2": feature_2,
                    "correlation": round(float(value), 6),
                    "suggested_drop_feature": drop,
                    "reason": reason,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["feature_1", "feature_2", "correlation", "suggested_drop_feature", "reason"],
    ).sort_values("correlation", key=lambda s: s.abs(), ascending=False)


def time_split_training(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.Series(sorted(pd.to_datetime(train["dt"], errors="coerce").dropna().unique()))
    if len(dates) < 10:
        raise ValueError("Not enough training dates for internal time-aware split.")
    split_date = pd.Timestamp(dates.iloc[int(len(dates) * 0.8)])
    inner_train = train[pd.to_datetime(train["dt"], errors="coerce") < split_date]
    inner_valid = train[pd.to_datetime(train["dt"], errors="coerce") >= split_date]
    return inner_train, inner_valid


def fit_elastic_net(train: pd.DataFrame, candidates: list[str]) -> tuple[pd.DataFrame | None, str, dict[str, Any]]:
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import ElasticNet
        from sklearn.metrics import mean_absolute_error
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        return None, "skipped_missing_sklearn", {"error": str(exc)}

    try:
        import optuna  # type: ignore

        optuna_available = True
    except Exception:
        optuna = None
        optuna_available = False

    model_data = train.dropna(subset=[TARGET]).copy()
    inner_train, inner_valid = time_split_training(model_data)
    x_train = inner_train[candidates]
    y_train = inner_train[TARGET]
    x_valid = inner_valid[candidates]
    y_valid = inner_valid[TARGET]

    def build_model(alpha: float, l1_ratio: float) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "elastic_net",
                    ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000, random_state=42),
                ),
            ]
        )

    if optuna_available:
        def objective(trial: Any) -> float:
            alpha = trial.suggest_float("alpha", 1e-4, 10.0, log=True)
            l1_ratio = trial.suggest_float("l1_ratio", 0.05, 1.0)
            model = build_model(alpha, l1_ratio)
            model.fit(x_train, y_train)
            return float(mean_absolute_error(y_valid, model.predict(x_valid)))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=30, show_progress_bar=False)
        best_params = study.best_params
        selection_method = "elastic_net_optuna"
    else:
        best_score = np.inf
        best_params = {"alpha": 0.1, "l1_ratio": 0.5}
        for alpha in [0.001, 0.01, 0.1, 1.0, 10.0]:
            for l1_ratio in [0.1, 0.5, 0.9, 1.0]:
                model = build_model(alpha, l1_ratio)
                model.fit(x_train, y_train)
                score = float(mean_absolute_error(y_valid, model.predict(x_valid)))
                if score < best_score:
                    best_score = score
                    best_params = {"alpha": alpha, "l1_ratio": l1_ratio}
        selection_method = "elastic_net_grid_fallback_optuna_unavailable"

    final_model = build_model(float(best_params["alpha"]), float(best_params["l1_ratio"]))
    final_model.fit(model_data[candidates], model_data[TARGET])
    coefficients = final_model.named_steps["elastic_net"].coef_
    selected = pd.DataFrame(
        {
            "feature_name": candidates,
            "coefficient": coefficients,
            "selected": np.abs(coefficients) > 1e-12,
            "absolute_coefficient": np.abs(coefficients),
            "selection_method": selection_method,
        }
    ).sort_values("absolute_coefficient", ascending=False)

    valid_predictions = final_model.predict(x_valid)
    metrics = metric_summary(y_valid, valid_predictions)
    details = {
        "selection_method": selection_method,
        "best_alpha": best_params["alpha"],
        "best_l1_ratio": best_params["l1_ratio"],
        "internal_validation_rows": len(inner_valid),
        **metrics,
    }
    return selected, selection_method, details


def run() -> None:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"{INPUT_CSV} not found. Run create_pedestrian_time_series_splits.py first.")

    data = pd.read_csv(INPUT_CSV, dtype={"counter_id": "string"})
    train = data[data["split"].eq("train")].copy()
    if train.empty:
        raise ValueError("Training split is empty.")

    numeric = numeric_candidates(train)
    pearson = correlation_pairs(numeric, method="pearson")
    spearman = correlation_pairs(numeric, method="spearman")
    pearson.to_csv(PEARSON_CSV, index=False)
    spearman.to_csv(SPEARMAN_CSV, index=False)

    candidates = numeric.columns.tolist()
    selected, elastic_status, elastic_details = fit_elastic_net(train, candidates)
    if selected is None:
        selected = pd.DataFrame(
            columns=["feature_name", "coefficient", "selected", "absolute_coefficient", "selection_method"]
        )
    selected.to_csv(ELASTIC_SELECTED_CSV, index=False)

    redundant = set(pearson["suggested_drop_feature"].dropna().tolist())
    redundant.update(spearman["suggested_drop_feature"].dropna().tolist())
    elastic_lookup = selected.set_index("feature_name")["selected"].to_dict() if not selected.empty else {}

    recommended = pd.DataFrame(
        {
            "feature_name": candidates,
            "correlation_selected": [feature not in redundant for feature in candidates],
            "elastic_net_selected": [bool(elastic_lookup.get(feature, False)) for feature in candidates],
            "target": TARGET,
            "notes": [
                "Candidate is point-in-time safe if generated by build_pedestrian_vintage_features.py."
                + (" Redundant at correlation threshold 0.95." if feature in redundant else "")
                for feature in candidates
            ],
        }
    )
    recommended.to_csv(RECOMMENDED_CSV, index=False)

    report = "\n".join(
        [
            "# Pedestrian feature selection report",
            "",
            f"- Input rows: {len(data):,}",
            f"- Training rows used: {len(train):,}",
            f"- Numeric candidate features: {len(candidates):,}",
            f"- Pearson high-correlation pairs: {len(pearson):,}",
            f"- Spearman high-correlation pairs: {len(spearman):,}",
            f"- Target column: `{TARGET}`",
            f"- Elastic Net status: {elastic_status}",
            f"- Elastic Net selected features: {int(selected['selected'].sum()) if not selected.empty else 0:,}",
            "",
            "Elastic Net uses a chronological internal split inside the training period. It does not use random splitting.",
            "",
            "## Elastic Net details",
            "",
            markdown_table(pd.DataFrame([elastic_details])),
            "",
            "## Top Elastic Net features",
            "",
            markdown_table(selected.head(20)),
            "",
            "## Top Pearson pairs",
            "",
            markdown_table(pearson.head(20)),
            "",
        ]
    )
    REPORT_MD.write_text(report, encoding="utf-8")

    print(f"Training rows: {len(train):,}")
    print(f"Numeric candidate features: {len(candidates):,}")
    print(f"Pearson high-correlation pairs: {len(pearson):,}")
    print(f"Spearman high-correlation pairs: {len(spearman):,}")
    print(f"Elastic Net status: {elastic_status}")
    print(f"Elastic Net selected features: {int(selected['selected'].sum()) if not selected.empty else 0:,}")
    print(f"Wrote {PEARSON_CSV}")
    print(f"Wrote {SPEARMAN_CSV}")
    print(f"Wrote {ELASTIC_SELECTED_CSV}")
    print(f"Wrote {RECOMMENDED_CSV}")
    print(f"Wrote {REPORT_MD}")


if __name__ == "__main__":
    run()
