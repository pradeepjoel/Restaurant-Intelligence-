"""
Executive dashboard for the GitHub submission.

This Streamlit app explains the project using the generated, validated outputs.
It does not rerun the raw-data pipeline.

Run from the github_submission folder:
    streamlit run executive_dashboard.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components


ROOT = Path(__file__).resolve().parent
SHAREABLE = ROOT / "rennes_pedestrian_forecasting" / "outputs" / "shareable_outputs"
RENNES_REPORTS = ROOT / "rennes_pedestrian_forecasting" / "reports"
RESTAURANT_OUTPUTS = ROOT / "restaurant_location_intelligence" / "outputs"

VINTAGE_CSV = SHAREABLE / "final_pedestrian_vintage_dataset_readable.csv"
PREDICTIONS_CSV = SHAREABLE / "final_pedestrian_predictions_readable.csv"
METRICS_CSV = SHAREABLE / "final_pedestrian_model_metrics_readable.csv"
FEATURES_CSV = SHAREABLE / "final_selected_features_readable.csv"
DATA_DICTIONARY_CSV = SHAREABLE / "final_data_dictionary.csv"
VALIDATION_REPORT = SHAREABLE / "shareable_outputs_deep_validation_report.md"
COMPLIANCE_CSV = RENNES_REPORTS / "methodology" / "methodology_compliance_audit.csv"
RESTAURANT_CONTEXT_CSV = RESTAURANT_OUTPUTS / "restaurant_complete_location_intelligence_features.csv"
RESTAURANT_DAILY_CSV = RESTAURANT_OUTPUTS / "restaurant_daily_context_features_with_events.csv"
RESTAURANT_MAP_HTML = RESTAURANT_OUTPUTS / "restaurant_full_static_map.html"

METRIC_COLUMNS = ["MAE", "RMSE", "WAPE", "MAPE", "Bias"]


st.set_page_config(
    page_title="Restaurant Intelligence Demo",
    layout="wide",
)


def read_markdown(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def numeric_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in METRIC_COLUMNS + ["rows", "metric_priority"]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def format_pct(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{float(value) * 100:.2f}%"


def metric_card(label: str, value: object, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


def best_holdout_model(metrics: pd.DataFrame) -> pd.Series | None:
    if metrics.empty or "MAE" not in metrics.columns:
        return None
    holdout = metrics[metrics.get("evaluation_window", pd.Series(dtype=str)).eq("evaluation_holdout")].copy()
    if holdout.empty:
        holdout = metrics[metrics.get("metric_priority", pd.Series(dtype=float)).eq(1)].copy()
    if holdout.empty:
        return None
    return holdout.sort_values("MAE", na_position="last").iloc[0]


def dashboard_header() -> None:
    st.title("Restaurant Intelligence & Rennes Pedestrian Forecasting")
    st.caption(
        "A clean demo view of the geospatial restaurant intelligence work and the point-in-time safe Rennes pedestrian forecasting pipeline."
    )


def overview_tab(vintage: pd.DataFrame, predictions: pd.DataFrame, metrics: pd.DataFrame, compliance: pd.DataFrame) -> None:
    st.subheader("What We Built")
    st.markdown(
        """
        This project has two connected parts:

        1. **Restaurant location intelligence** enriches restaurant addresses with static spatial context: population, establishments, BPE facilities, OSM POIs, transport access, weather/calendar signals, and events.
        2. **Rennes pedestrian forecasting** turns Eco-counter pedestrian data into a point-in-time safe forecasting table, then evaluates baselines and learned models.
        """
    )

    best = best_holdout_model(metrics)
    validation_pass = 0
    validation_fail = 0
    if not compliance.empty and "status" in compliance.columns:
        validation_pass = int(compliance["status"].eq("PASS").sum())
        validation_fail = int(compliance["status"].eq("FAIL").sum())

    cols = st.columns(5)
    with cols[0]:
        metric_card("Modeling rows", f"{len(vintage):,}")
    with cols[1]:
        metric_card("Prediction rows", f"{len(predictions):,}")
    with cols[2]:
        metric_card("Counters", f"{vintage['counter_id'].nunique():,}" if "counter_id" in vintage else "n/a")
    with cols[3]:
        metric_card("Audit checks", f"{validation_pass} PASS / {validation_fail} FAIL")
    with cols[4]:
        metric_card("Best learned model", best["model"] if best is not None else "n/a")

    if best is not None:
        st.success(
            f"Headline score: {best['model']} reached MAE {best['MAE']:.2f}, "
            f"RMSE {best['RMSE']:.2f}, and WAPE {format_pct(best['WAPE'])} on the holdout evaluation."
        )

    st.subheader("Project Flow")
    st.markdown(
        """
        `Raw data sources`
        -> `safe feature engineering`
        -> `chronological train / validation / evaluation splits`
        -> `feature selection`
        -> `walk-forward validation`
        -> `final shareable outputs`
        """
    )

    st.subheader("What To Say In The Meeting")
    st.markdown(
        """
        - We made the forecasting data **point-in-time safe**, so features only use information available before prediction time.
        - We created safe lag and rolling features after checking live API publication delay.
        - We used chronological splits, not random splits.
        - Random Forest was the best learned model in holdout testing.
        - The final shareable files are already validated and ready to review.
        """
    )


def methodology_tab(vintage: pd.DataFrame, compliance: pd.DataFrame) -> None:
    st.subheader("Methodology Compliance")
    if compliance.empty:
        st.warning("Methodology compliance file was not found.")
    else:
        status_counts = compliance["status"].value_counts().reset_index()
        status_counts.columns = ["status", "checks"]
        left, right = st.columns([1, 2])
        with left:
            st.dataframe(status_counts, use_container_width=True, hide_index=True)
        with right:
            st.dataframe(compliance, use_container_width=True, hide_index=True)

    st.subheader("Point-In-Time / Vintage Logic")
    st.markdown(
        """
        The forecasting table uses `publication_delay_days` and source availability metadata. Current-day actual pedestrian counts are not used as features.

        Safe features:

        - `pedestrian_lag_safe_7d`
        - `pedestrian_lag_safe_14d`
        - `pedestrian_rolling_safe_7d`
        - `pedestrian_rolling_safe_28d`
        """
    )

    if not vintage.empty:
        meta_cols = [
            column
            for column in [
                "dt",
                "counter_id",
                "hour_bucket",
                "pedestrian_count",
                "publication_delay_days",
                "latest_source_date_available_for_features",
                "pedestrian_lag_safe_7d",
                "pedestrian_rolling_safe_7d",
            ]
            if column in vintage.columns
        ]
        st.dataframe(vintage[meta_cols].head(30), use_container_width=True, hide_index=True)

    st.subheader("Honest Caveats")
    st.info(
        "The framework satisfies the core methodology. Two refinements remain if the review requires the strictest interpretation: "
        "make the training split exactly 60% by row/date, and add daily retraining of the best learned model during final evaluation. "
        "The current final day-by-day production artifact uses safe baseline models for speed, while Random Forest and XGBoost are evaluated in holdout and walk-forward CV."
    )


def metrics_tab(metrics: pd.DataFrame) -> None:
    st.subheader("Model Scores")
    if metrics.empty:
        st.warning("Metrics file was not found.")
        return

    st.dataframe(metrics, use_container_width=True, hide_index=True)

    holdout = metrics[metrics.get("evaluation_window", pd.Series(dtype=str)).eq("evaluation_holdout")].copy()
    if not holdout.empty:
        st.subheader("Holdout Evaluation")
        fig = px.bar(
            holdout.sort_values("MAE"),
            x="model",
            y="MAE",
            color="model",
            text="MAE",
            title="Holdout MAE by Model",
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="MAE")
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    cv = metrics[metrics.get("metric_source", pd.Series(dtype=str)).eq("walk_forward_cv")].copy()
    if not cv.empty:
        st.subheader("Walk-Forward CV Average")
        cv_summary = cv.groupby("model", as_index=False)[METRIC_COLUMNS].mean().sort_values("MAE")
        st.dataframe(cv_summary.round(4), use_container_width=True, hide_index=True)
        fig = px.line(
            cv.sort_values(["model", "fold"]),
            x="fold",
            y="MAE",
            color="model",
            markers=True,
            title="Walk-Forward CV MAE by Fold",
        )
        st.plotly_chart(fig, use_container_width=True)


def predictions_tab(predictions: pd.DataFrame) -> None:
    st.subheader("Actual vs Predicted")
    if predictions.empty:
        st.warning("Prediction file was not found.")
        return

    counter_names = sorted(predictions["counter_name"].dropna().unique().tolist())
    model_names = sorted(predictions["model_name"].dropna().unique().tolist())
    hour_buckets = sorted(predictions["hour_bucket"].dropna().unique().tolist())

    controls = st.columns(3)
    with controls[0]:
        counter = st.selectbox("Counter", counter_names)
    with controls[1]:
        model = st.selectbox("Model", model_names)
    with controls[2]:
        hour_bucket = st.selectbox("Hour bucket", hour_buckets, index=hour_buckets.index("afternoon") if "afternoon" in hour_buckets else 0)

    filtered = predictions[
        predictions["counter_name"].eq(counter)
        & predictions["model_name"].eq(model)
        & predictions["hour_bucket"].eq(hour_bucket)
    ].copy()
    filtered["dt"] = pd.to_datetime(filtered["dt"], errors="coerce")
    filtered = filtered.sort_values("dt")

    if filtered.empty:
        st.warning("No rows match the selected filters.")
        return

    plot_data = filtered.melt(
        id_vars=["dt"],
        value_vars=["actual", "prediction"],
        var_name="series",
        value_name="pedestrian_count",
    )
    fig = px.line(
        plot_data,
        x="dt",
        y="pedestrian_count",
        color="series",
        title=f"{counter} | {hour_bucket} | {model}",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Pedestrian count")
    st.plotly_chart(fig, use_container_width=True)

    cols = st.columns(4)
    with cols[0]:
        metric_card("Rows", f"{len(filtered):,}")
    with cols[1]:
        metric_card("Average absolute error", f"{filtered['absolute_error'].mean():.2f}")
    with cols[2]:
        metric_card("Median absolute error", f"{filtered['absolute_error'].median():.2f}")
    with cols[3]:
        metric_card("Date range", f"{filtered['dt'].min().date()} to {filtered['dt'].max().date()}")

    st.dataframe(filtered.head(100), use_container_width=True, hide_index=True)


def features_tab(features: pd.DataFrame, dictionary: pd.DataFrame) -> None:
    st.subheader("Selected Features")
    if features.empty:
        st.warning("Selected features file was not found.")
    else:
        st.dataframe(features, use_container_width=True, hide_index=True)
        selected_mask = features["selected"].astype(str).str.lower().eq("true") if "selected" in features.columns else pd.Series(False, index=features.index)
        selected = features[selected_mask].copy()
        if not selected.empty and "absolute_coefficient" in selected.columns:
            fig = px.bar(
                selected.sort_values("absolute_coefficient", ascending=True),
                x="absolute_coefficient",
                y="feature_name",
                orientation="h",
                title="Elastic Net Selected Features",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Data Dictionary")
    if dictionary.empty:
        st.warning("Data dictionary file was not found.")
    else:
        st.dataframe(dictionary, use_container_width=True, hide_index=True)


def restaurant_tab() -> None:
    st.subheader("Restaurant Location Intelligence")
    st.markdown(
        """
        This part demonstrates how restaurant addresses can be enriched with neighborhood context: population, business density, BPE facilities, OSM POIs, GTFS transport access, and events.
        """
    )

    static_context = load_csv(str(RESTAURANT_CONTEXT_CSV))
    daily_context = load_csv(str(RESTAURANT_DAILY_CSV))

    cols = st.columns(4)
    with cols[0]:
        metric_card("Restaurant static rows", f"{len(static_context):,}" if not static_context.empty else "n/a")
    with cols[1]:
        metric_card("Restaurant-day rows", f"{len(daily_context):,}" if not daily_context.empty else "n/a")
    with cols[2]:
        metric_card("Static feature columns", f"{len(static_context.columns):,}" if not static_context.empty else "n/a")
    with cols[3]:
        metric_card("Daily feature columns", f"{len(daily_context.columns):,}" if not daily_context.empty else "n/a")

    if not static_context.empty:
        st.dataframe(static_context.head(20), use_container_width=True, hide_index=True)

    if RESTAURANT_MAP_HTML.exists():
        with st.expander("Restaurant static map", expanded=True):
            components.html(RESTAURANT_MAP_HTML.read_text(encoding="utf-8"), height=650, scrolling=True)
    else:
        st.warning("Restaurant static map HTML was not found.")


def files_tab() -> None:
    st.subheader("What To Open First")
    files = [
        ("Executive README", ROOT / "README.md"),
        ("Final output README", SHAREABLE / "README_FINAL_OUTPUTS.md"),
        ("Readable metrics", METRICS_CSV),
        ("Readable predictions", PREDICTIONS_CSV),
        ("Readable modeling dataset", VINTAGE_CSV),
        ("Deep validation report", VALIDATION_REPORT),
    ]
    file_rows = []
    for label, path in files:
        file_rows.append(
            {
                "label": label,
                "path": str(path.relative_to(ROOT)),
                "exists": path.exists(),
                "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else None,
            }
        )
    st.dataframe(pd.DataFrame(file_rows), use_container_width=True, hide_index=True)

    st.subheader("Code Folders")
    st.code(
        "\n".join(
            [
                "rennes_pedestrian_forecasting/code/",
                "restaurant_location_intelligence/code/",
                "executive_dashboard.py",
            ]
        ),
        language="text",
    )


def main() -> None:
    dashboard_header()

    vintage = load_csv(str(VINTAGE_CSV))
    predictions = load_csv(str(PREDICTIONS_CSV))
    metrics = numeric_metrics(load_csv(str(METRICS_CSV)))
    features = load_csv(str(FEATURES_CSV))
    dictionary = load_csv(str(DATA_DICTIONARY_CSV))
    compliance = load_csv(str(COMPLIANCE_CSV))

    tabs = st.tabs(
        [
            "Overview",
            "Methodology",
            "Scores",
            "Predictions",
            "Features",
            "Restaurant Context",
            "Files",
        ]
    )
    with tabs[0]:
        overview_tab(vintage, predictions, metrics, compliance)
    with tabs[1]:
        methodology_tab(vintage, compliance)
    with tabs[2]:
        metrics_tab(metrics)
    with tabs[3]:
        predictions_tab(predictions)
    with tabs[4]:
        features_tab(features, dictionary)
    with tabs[5]:
        restaurant_tab()
    with tabs[6]:
        files_tab()


if __name__ == "__main__":
    main()
