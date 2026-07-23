"""
Machine-Learning Results Interface
==================================

Provides the Streamlit interface for:

- Reviewing the selected ML recommendation.
- Choosing the recommended model or an approved alternative.
- Building the model only after user approval.
- Displaying test performance and diagnostic outputs.
- Generating a management-oriented AI narrative.

All numerical modelling is performed by ``ml_engine.py``.
The AI receives only calculated model results, not the complete CSV.
"""

from __future__ import annotations

from typing import Any

import plotly.express as px
import streamlit as st

from config import AppSettings
from ml_engine import (
    MLBuildError,
    MLTrainingResult,
    train_selected_model,
)
from ml_insight_models import MLInsightReport
from ml_insight_service import (
    MLInsightServiceError,
    generate_ml_insights,
)
from ml_insight_ui import display_ml_insight_report


# ---------------------------------------------------------------------------
# Display names
# ---------------------------------------------------------------------------

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree_classifier": "Decision Tree Classifier",
    "random_forest_classifier": "Random Forest Classifier",
    "linear_regression": "Linear Regression",
    "decision_tree_regressor": "Decision Tree Regressor",
    "random_forest_regressor": "Random Forest Regressor",
    "kmeans": "K-Means Clustering",
}


METRIC_DISPLAY_NAMES = {
    "accuracy": "Accuracy",
    "precision_weighted": "Weighted Precision",
    "recall_weighted": "Weighted Recall",
    "f1_weighted": "Weighted F1",
    "roc_auc": "ROC-AUC",
    "roc_auc_weighted_ovr": "Weighted ROC-AUC",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "silhouette": "Silhouette Score",
    "davies_bouldin": "Davies–Bouldin Index",
    "inertia": "Inertia",
}


# ---------------------------------------------------------------------------
# General helpers
# ---------------------------------------------------------------------------

def _format_model_name(model_name: str) -> str:
    """Return a business-friendly model name."""

    return MODEL_DISPLAY_NAMES.get(
        model_name,
        model_name.replace("_", " ").title(),
    )


def _format_metric_name(metric_name: str) -> str:
    """Return a readable metric name."""

    return METRIC_DISPLAY_NAMES.get(
        metric_name,
        metric_name.replace("_", " ").title(),
    )


def _format_metric_value(
    metric_name: str,
    metric_value: float,
) -> str:
    """Format metrics appropriately for display."""

    proportion_metrics = {
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "roc_auc",
        "roc_auc_weighted_ovr",
    }

    if metric_name in proportion_metrics:
        return f"{metric_value:.3f}"

    return f"{metric_value:,.3f}"


def _display_metric_cards(
    metrics: dict[str, float],
) -> None:
    """Display model metrics in responsive rows."""

    metric_items = list(metrics.items())

    for start_index in range(
        0,
        len(metric_items),
        4,
    ):
        current_metrics = metric_items[
            start_index:start_index + 4
        ]

        metric_columns = st.columns(
            len(current_metrics)
        )

        for column, (
            metric_name,
            metric_value,
        ) in zip(
            metric_columns,
            current_metrics,
        ):
            column.metric(
                _format_metric_name(
                    metric_name
                ),
                _format_metric_value(
                    metric_name,
                    metric_value,
                ),
            )


def _display_sample_summary(
    sample_summary: dict[str, int],
) -> None:
    """Display information about the data used by the model."""

    if not sample_summary:
        return

    st.markdown("### Data Used")

    summary_items = list(
        sample_summary.items()
    )

    for start_index in range(
        0,
        len(summary_items),
        4,
    ):
        current_items = summary_items[
            start_index:start_index + 4
        ]

        summary_columns = st.columns(
            len(current_items)
        )

        for column, (
            summary_name,
            summary_value,
        ) in zip(
            summary_columns,
            current_items,
        ):
            display_name = (
                summary_name
                .replace("_", " ")
                .title()
            )

            column.metric(
                display_name,
                f"{summary_value:,}",
            )


def _display_warnings(
    warnings: list[str],
) -> None:
    """Display preprocessing notes and modelling cautions."""

    if not warnings:
        return

    with st.expander(
        "Preprocessing notes",
        expanded=False,
    ):
        for warning in warnings:
            st.warning(warning)


# ---------------------------------------------------------------------------
# Classification results
# ---------------------------------------------------------------------------

def _display_classification_results(
    result: MLTrainingResult,
    file_signature: str,
) -> None:
    """Display classification metrics and diagnostics."""

    st.markdown("## Test-Set Performance")

    _display_metric_cards(
        result.metrics
    )

    if result.confusion_matrix_table is not None:
        st.markdown("### Confusion Matrix")

        st.dataframe(
            result.confusion_matrix_table,
            use_container_width=True,
        )

    if (
        result.feature_importance is not None
        and not result.feature_importance.empty
    ):
        st.markdown("### Most Influential Features")

        importance_data = (
            result.feature_importance
            .sort_values(
                "Importance",
                ascending=True,
            )
        )

        figure = px.bar(
            importance_data,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Relative Feature Influence",
        )

        figure.update_layout(
            template="plotly_white",
            yaxis_title="Feature",
            xaxis_title="Relative influence",
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
            key=(
                f"classification_importance_"
                f"{file_signature}"
            ),
        )

        st.caption(
            "Feature influence indicates association with predictions; "
            "it does not establish causation."
        )

    if result.predictions is not None:
        with st.expander(
            "View test predictions",
            expanded=False,
        ):
            st.dataframe(
                result.predictions,
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Regression results
# ---------------------------------------------------------------------------

def _display_regression_results(
    result: MLTrainingResult,
    file_signature: str,
) -> None:
    """Display regression metrics and diagnostics."""

    st.markdown("## Test-Set Performance")

    _display_metric_cards(
        result.metrics
    )

    if (
        result.predictions is not None
        and not result.predictions.empty
    ):
        st.markdown("### Actual Versus Predicted")

        prediction_figure = px.scatter(
            result.predictions,
            x="Actual",
            y="Predicted",
            title="Actual Versus Predicted Values",
        )

        minimum_value = min(
            result.predictions["Actual"].min(),
            result.predictions["Predicted"].min(),
        )

        maximum_value = max(
            result.predictions["Actual"].max(),
            result.predictions["Predicted"].max(),
        )

        prediction_figure.add_shape(
            type="line",
            x0=minimum_value,
            y0=minimum_value,
            x1=maximum_value,
            y1=maximum_value,
            line={
                "dash": "dash",
            },
        )

        prediction_figure.update_layout(
            template="plotly_white",
        )

        st.plotly_chart(
            prediction_figure,
            use_container_width=True,
            key=(
                f"regression_actual_predicted_"
                f"{file_signature}"
            ),
        )

        st.markdown("### Residual Distribution")

        residual_figure = px.histogram(
            result.predictions,
            x="Residual",
            nbins=20,
            title="Distribution of Prediction Errors",
        )

        residual_figure.update_layout(
            template="plotly_white",
        )

        st.plotly_chart(
            residual_figure,
            use_container_width=True,
            key=(
                f"regression_residuals_"
                f"{file_signature}"
            ),
        )

    if (
        result.feature_importance is not None
        and not result.feature_importance.empty
    ):
        st.markdown("### Most Influential Features")

        importance_data = (
            result.feature_importance
            .sort_values(
                "Importance",
                ascending=True,
            )
        )

        importance_figure = px.bar(
            importance_data,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Relative Feature Influence",
        )

        importance_figure.update_layout(
            template="plotly_white",
        )

        st.plotly_chart(
            importance_figure,
            use_container_width=True,
            key=(
                f"regression_importance_"
                f"{file_signature}"
            ),
        )

        st.caption(
            "Feature influence indicates association with predictions; "
            "it does not establish causation."
        )

    if result.predictions is not None:
        with st.expander(
            "View test predictions",
            expanded=False,
        ):
            st.dataframe(
                result.predictions,
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Clustering results
# ---------------------------------------------------------------------------

def _display_clustering_results(
    result: MLTrainingResult,
    file_signature: str,
) -> None:
    """Display clustering metrics, visualisation and profiles."""

    st.markdown("## Clustering Performance")

    _display_metric_cards(
        result.metrics
    )

    if result.selected_cluster_count is not None:
        st.success(
            f"The app selected {result.selected_cluster_count} clusters "
            "based primarily on the silhouette score."
        )

    if (
        result.cluster_selection_scores is not None
        and not result.cluster_selection_scores.empty
    ):
        with st.expander(
            "View cluster-count evaluation",
            expanded=False,
        ):
            st.dataframe(
                result.cluster_selection_scores,
                use_container_width=True,
                hide_index=True,
            )

    if (
        result.cluster_plot_data is not None
        and not result.cluster_plot_data.empty
    ):
        st.markdown("### Two-Dimensional Cluster View")

        cluster_figure = px.scatter(
            result.cluster_plot_data,
            x="Component_1",
            y="Component_2",
            color="Cluster",
            title="PCA View of the Customer or Record Clusters",
        )

        cluster_figure.update_layout(
            template="plotly_white",
            xaxis_title="Principal component 1",
            yaxis_title="Principal component 2",
        )

        st.plotly_chart(
            cluster_figure,
            use_container_width=True,
            key=(
                f"cluster_plot_"
                f"{file_signature}"
            ),
        )

        st.caption(
            "The two axes are PCA components created only for "
            "visualisation; they are not original business variables."
        )

    if (
        result.cluster_profile is not None
        and not result.cluster_profile.empty
    ):
        st.markdown("### Cluster Profiles")

        st.dataframe(
            result.cluster_profile,
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# Model result display
# ---------------------------------------------------------------------------

def display_ml_training_result(
    result: MLTrainingResult,
    file_signature: str,
) -> None:
    """Display the completed ML workflow."""

    st.divider()
    st.markdown("## Model Results")

    st.write(
        f"**Model:** {_format_model_name(result.model_name)}"
    )

    st.write(
        f"**Problem type:** {result.problem_type.title()}"
    )

    if result.target_column:
        st.write(
            f"**Target:** {result.target_column}"
        )

    st.write(
        "**Features:** "
        + ", ".join(result.feature_columns)
    )

    _display_sample_summary(
        result.sample_summary
    )

    _display_warnings(
        result.warnings
    )

    if result.problem_type == "classification":
        _display_classification_results(
            result=result,
            file_signature=file_signature,
        )

    elif result.problem_type == "regression":
        _display_regression_results(
            result=result,
            file_signature=file_signature,
        )

    else:
        _display_clustering_results(
            result=result,
            file_signature=file_signature,
        )


# ---------------------------------------------------------------------------
# AI model narrative
# ---------------------------------------------------------------------------

def display_ml_narrative_workflow(
    *,
    settings: AppSettings,
    training_result: MLTrainingResult,
    selected_recommendation: dict[str, Any],
    business_context: str,
    file_signature: str,
) -> None:
    """Generate and display the AI interpretation of model results."""

    st.divider()
    st.markdown("## Model Narrative")

    st.write(
        "The AI will interpret the calculated model metrics, "
        "predictions and feature influence in business language."
    )

    analyse_clicked = st.button(
        "Analyse Model Results",
        type="primary",
        key=(
            f"analyse_ml_results_"
            f"{file_signature}_"
            f"{training_result.model_name}"
        ),
        disabled=not bool(
            settings.openai_api_key
        ),
    )

    if not settings.openai_api_key:
        st.warning(
            "Configure the OpenAI API key before generating "
            "the model narrative."
        )

    if analyse_clicked:
        approved_configuration = st.session_state.get(
            "trained_ml_configuration",
            selected_recommendation,
        )

        with st.spinner(
            "Interpreting the calculated model results..."
        ):
            try:
                insight_report = generate_ml_insights(
                    api_key=(
                        settings.openai_api_key
                        or ""
                    ),
                    model=settings.openai_model,
                    training_result=training_result,
                    selected_recommendation=approved_configuration,
                    business_context=business_context,
                )

                st.session_state[
                    "ml_insight_report"
                ] = insight_report.model_dump()

            except MLInsightServiceError as error:
                st.error(
                    str(error)
                )

            except Exception as error:
                st.error(
                    "An unexpected error occurred while "
                    "interpreting the model results."
                )

                st.exception(
                    error
                )

    stored_report = st.session_state.get(
        "ml_insight_report"
    )

    if stored_report:
        try:
            validated_report = (
                MLInsightReport.model_validate(
                    stored_report
                )
            )

            display_ml_insight_report(
                validated_report
            )

        except Exception as error:
            st.warning(
                "The stored model narrative could not be displayed."
            )

            st.exception(
                error
            )


# ---------------------------------------------------------------------------
# Model-building workflow
# ---------------------------------------------------------------------------

def display_model_building_workflow(
    *,
    settings: AppSettings,
    dataframe: Any,
    selected_recommendation: dict[str, Any],
    business_context: str,
    file_signature: str,
) -> None:
    """
    Display model approval, selection, training and narrative workflow.

    Parameters
    ----------
    settings:
        Application settings containing the OpenAI configuration.

    dataframe:
        Uploaded dataset.

    selected_recommendation:
        Recommendation selected by the user.

    business_context:
        User's description of the dataset and business objective.

    file_signature:
        Stable identifier used for Streamlit widget keys.
    """

    st.divider()
    st.markdown("## Build the Selected Model")

    recommended_model = str(
        selected_recommendation.get(
            "recommended_model",
            "",
        )
    )

    alternative_models = [
        str(model)
        for model in selected_recommendation.get(
            "alternative_models",
            [],
        )
    ]

    available_models = list(
        dict.fromkeys(
            [
                recommended_model,
                *alternative_models,
            ]
        )
    )

    selected_model = st.selectbox(
        "Choose the model to build",
        options=available_models,
        format_func=_format_model_name,
        key=(
            f"approved_ml_model_"
            f"{file_signature}"
        ),
    )

    st.caption(
        "The first option is the AI-recommended model. "
        "You may select one of the proposed alternatives."
    )

    build_clicked = st.button(
        "Build and Evaluate Model",
        type="primary",
        key=(
            f"build_ml_model_"
            f"{file_signature}"
        ),
    )

    if build_clicked:
        approved_configuration = (
            selected_recommendation.copy()
        )

        approved_configuration[
            "recommended_model"
        ] = selected_model

        # Earlier results no longer apply to a newly approved configuration.
        st.session_state.pop(
            "trained_ml_result",
            None,
        )

        st.session_state.pop(
            "ml_insight_report",
            None,
        )

        with st.spinner(
            "Preparing the data, training the model and "
            "evaluating the results..."
        ):
            try:
                training_result = train_selected_model(
                    dataframe=dataframe,
                    recommendation=approved_configuration,
                )

                st.session_state[
                    "trained_ml_result"
                ] = training_result

                st.session_state[
                    "trained_ml_configuration"
                ] = approved_configuration

                st.success(
                    "The model was built and evaluated successfully."
                )

            except MLBuildError as error:
                st.error(
                    str(error)
                )

            except Exception as error:
                st.error(
                    "An unexpected error occurred while "
                    "building the model."
                )

                st.exception(
                    error
                )

    stored_result = st.session_state.get(
        "trained_ml_result"
    )

    trained_configuration = st.session_state.get(
        "trained_ml_configuration"
    )

    result_matches_selection = (
        isinstance(
            stored_result,
            MLTrainingResult,
        )
        and isinstance(
            trained_configuration,
            dict,
        )
        and trained_configuration.get(
            "recommended_model"
        ) == selected_model
    )

    if result_matches_selection:
        display_ml_training_result(
            result=stored_result,
            file_signature=file_signature,
        )

        display_ml_narrative_workflow(
            settings=settings,
            training_result=stored_result,
            selected_recommendation=selected_recommendation,
            business_context=business_context,
            file_signature=file_signature,
        )

    elif isinstance(
        stored_result,
        MLTrainingResult,
    ):
        st.info(
            "The selected model differs from the model already built. "
            "Click **Build and Evaluate Model** to evaluate this selection."
        )