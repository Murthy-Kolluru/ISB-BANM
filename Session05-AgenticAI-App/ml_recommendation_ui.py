"""
Machine-Learning Recommendation Interface
=========================================

Displays AI-generated machine-learning recommendations and allows the user to:

- Generate initial recommendations.
- Ask for different or additional recommendations.
- Review targets, features, models and metrics.
- Select one recommendation for model building.

The actual model training is handled separately.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import AppSettings
from ml_service import (
    MLServiceError,
    generate_ml_recommendations,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_STORED_ML_RECOMMENDATIONS = 8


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
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1 Score",
    "roc_auc": "ROC-AUC",
    "mae": "MAE",
    "rmse": "RMSE",
    "r2": "R²",
    "silhouette": "Silhouette Score",
    "davies_bouldin": "Davies–Bouldin Index",
}


# ---------------------------------------------------------------------------
# Recommendation state helpers
# ---------------------------------------------------------------------------

def reset_ml_recommendation_state() -> None:
    """Clear ML recommendations, selections and model results."""

    state_keys = {
        "ml_recommendations",
        "ml_dataset_observation",
        "ml_cautions",
        "ml_generation_message",
        "selected_ml_recommendation",
        "trained_ml_result",
        "ml_insight_report",
    }

    for key in state_keys:
        st.session_state.pop(key, None)


def ml_recommendation_identity(
    recommendation: dict[str, Any],
) -> tuple[Any, ...]:
    """Create a comparable identity for an ML recommendation."""

    return (
        recommendation.get("problem_type"),
        recommendation.get("target_column"),
        tuple(recommendation.get("feature_columns", [])),
        recommendation.get("recommended_model"),
    )


def merge_ml_recommendations(
    existing_recommendations: list[dict[str, Any]],
    new_recommendations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add new recommendations while avoiding duplicates."""

    combined_recommendations = [
        recommendation.copy()
        for recommendation in existing_recommendations
    ]

    existing_identities = {
        ml_recommendation_identity(recommendation)
        for recommendation in combined_recommendations
    }

    for recommendation in new_recommendations:
        identity = ml_recommendation_identity(
            recommendation
        )

        if identity not in existing_identities:
            combined_recommendations.append(
                recommendation.copy()
            )
            existing_identities.add(identity)

        if (
            len(combined_recommendations)
            >= MAX_STORED_ML_RECOMMENDATIONS
        ):
            break

    for index, recommendation in enumerate(
        combined_recommendations,
        start=1,
    ):
        recommendation["recommendation_id"] = index

    return combined_recommendations


# ---------------------------------------------------------------------------
# OpenAI request
# ---------------------------------------------------------------------------

def request_ml_recommendations(
    *,
    settings: AppSettings,
    dataset_profile: dict[str, Any],
    business_context: str,
    additional_request: str | None,
    append_to_existing: bool,
) -> bool:
    """
    Call OpenAI and store validated ML recommendations.

    Returns
    -------
    bool
        True when recommendations are generated successfully.
    """

    if not settings.openai_api_key:
        st.error(
            "The OpenAI API key is missing. "
            "Add it to the local `.env` file."
        )
        return False

    try:
        recommendation_set = generate_ml_recommendations(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            dataset_profile=dataset_profile,
            business_context=business_context,
            additional_request=additional_request,
        )

    except MLServiceError as error:
        st.error(str(error))
        return False

    new_recommendations = [
        recommendation.model_dump()
        for recommendation in recommendation_set.recommendations
    ]

    existing_recommendations = st.session_state.get(
        "ml_recommendations",
        [],
    )

    if append_to_existing:
        final_recommendations = merge_ml_recommendations(
            existing_recommendations,
            new_recommendations,
        )

        number_added = (
            len(final_recommendations)
            - len(existing_recommendations)
        )

        st.session_state["ml_generation_message"] = (
            f"Added {number_added} new ML recommendation"
            f"{'' if number_added == 1 else 's'}."
        )

    else:
        final_recommendations = new_recommendations

        st.session_state.pop(
            "selected_ml_recommendation",
            None,
        )

        st.session_state.pop(
            "trained_ml_result",
            None,
        )

        st.session_state.pop(
            "ml_insight_report",
            None,
        )

        st.session_state["ml_generation_message"] = (
            f"Generated {len(final_recommendations)} "
            "machine-learning recommendations."
        )

    st.session_state[
        "ml_recommendations"
    ] = final_recommendations

    st.session_state[
        "ml_dataset_observation"
    ] = recommendation_set.dataset_observation

    st.session_state[
        "ml_cautions"
    ] = recommendation_set.cautions

    return True


# ---------------------------------------------------------------------------
# Display helpers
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


def _display_text_list(
    heading: str,
    items: list[str],
) -> None:
    """Display a heading followed by bullet points."""

    if not items:
        return

    st.markdown(f"**{heading}**")

    for item in items:
        st.markdown(f"- {item}")


def display_ml_recommendation_card(
    *,
    recommendation: dict[str, Any],
    recommendation_index: int,
    file_signature: str,
) -> None:
    """Display one ML recommendation and its selection button."""

    title = recommendation.get(
        "title",
        f"Recommendation {recommendation_index + 1}",
    )

    problem_type = str(
        recommendation.get(
            "problem_type",
            "",
        )
    ).title()

    target_column = (
        recommendation.get("target_column")
        or "Not applicable"
    )

    feature_columns = recommendation.get(
        "feature_columns",
        [],
    )

    recommended_model = _format_model_name(
        str(
            recommendation.get(
                "recommended_model",
                "",
            )
        )
    )

    alternative_models = [
        _format_model_name(str(model))
        for model in recommendation.get(
            "alternative_models",
            [],
        )
    ]

    metrics = [
        _format_metric_name(str(metric))
        for metric in recommendation.get(
            "evaluation_metrics",
            [],
        )
    ]

    selected_recommendation = st.session_state.get(
        "selected_ml_recommendation"
    )

    is_selected = (
        selected_recommendation is not None
        and ml_recommendation_identity(
            selected_recommendation
        )
        == ml_recommendation_identity(
            recommendation
        )
    )

    with st.container(border=True):
        st.markdown(
            f"### {recommendation_index + 1}. {title}"
        )

        st.write(
            f"**Business objective:** "
            f"{recommendation.get('business_objective', '')}"
        )

        overview_columns = st.columns(3)

        overview_columns[0].markdown(
            f"**Problem type**  \n{problem_type}"
        )

        overview_columns[1].markdown(
            f"**Target**  \n{target_column}"
        )

        overview_columns[2].markdown(
            f"**Recommended model**  \n{recommended_model}"
        )

        st.markdown("**Proposed features**")

        st.write(
            ", ".join(feature_columns)
            if feature_columns
            else "No features proposed."
        )

        st.markdown("**Evaluation metrics**")

        st.write(
            ", ".join(metrics)
            if metrics
            else "No metrics proposed."
        )

        if alternative_models:
            st.markdown("**Alternative models**")

            st.write(
                ", ".join(alternative_models)
            )

        st.write(
            f"**Why this may work:** "
            f"{recommendation.get('rationale', '')}"
        )

        st.write(
            f"**Potential business value:** "
            f"{recommendation.get('business_value', '')}"
        )

        risks = recommendation.get(
            "risks_and_cautions",
            [],
        )

        if risks:
            with st.expander(
                "Risks and cautions",
                expanded=False,
            ):
                _display_text_list(
                    "Review before modelling",
                    risks,
                )

        if is_selected:
            st.success(
                "Selected for model building"
            )

        select_clicked = st.button(
            (
                "Selected"
                if is_selected
                else "Select This Recommendation"
            ),
            key=(
                f"select_ml_recommendation_"
                f"{file_signature}_"
                f"{recommendation_index}"
            ),
            disabled=is_selected,
            type=(
                "secondary"
                if is_selected
                else "primary"
            ),
        )

        if select_clicked:
            st.session_state[
                "selected_ml_recommendation"
            ] = recommendation.copy()

            st.session_state.pop(
                "trained_ml_result",
                None,
            )

            st.session_state.pop(
                "ml_insight_report",
                None,
            )

            st.rerun()


# ---------------------------------------------------------------------------
# Main Tab 2 recommendation interface
# ---------------------------------------------------------------------------

def display_ml_recommendation_workflow(
    *,
    settings: AppSettings,
    dataset_profile: dict[str, Any],
    business_context: str,
    file_signature: str,
) -> None:
    """Display ML recommendation and selection workflow."""

    st.subheader("AI Machine-Learning Recommendations")

    st.write(
        "The AI reviews the dataset profile and proposes feasible "
        "classification, regression or clustering use cases."
    )

    if not business_context:
        st.info(
            "No business description was provided. "
            "Recommendations will rely mainly on the available columns."
        )

    existing_recommendations = st.session_state.get(
        "ml_recommendations",
        [],
    )

    additional_request = st.text_area(
        "Ask for a different machine-learning use case",
        placeholder=(
            "Example: Suggest a customer segmentation model, "
            "or focus on predicting conversion."
        ),
        key=f"ml_request_{file_signature}",
        height=100,
    ).strip()

    if not existing_recommendations:
        suggest_clicked = st.button(
            "Suggest ML Models",
            type="primary",
            key=f"suggest_ml_models_{file_signature}",
        )

        if suggest_clicked:
            with st.spinner(
                "Reviewing the dataset for feasible ML use cases..."
            ):
                request_ml_recommendations(
                    settings=settings,
                    dataset_profile=dataset_profile,
                    business_context=business_context,
                    additional_request=additional_request or None,
                    append_to_existing=False,
                )

    else:
        button_columns = st.columns(2)

        add_clicked = button_columns[0].button(
            "Add Requested ML Options",
            type="primary",
            disabled=not bool(additional_request),
            key=f"add_ml_models_{file_signature}",
        )

        regenerate_clicked = button_columns[1].button(
            "Regenerate All ML Recommendations",
            key=f"regenerate_ml_models_{file_signature}",
        )

        if add_clicked:
            with st.spinner(
                "Preparing additional ML recommendations..."
            ):
                request_ml_recommendations(
                    settings=settings,
                    dataset_profile=dataset_profile,
                    business_context=business_context,
                    additional_request=additional_request,
                    append_to_existing=True,
                )

        if regenerate_clicked:
            with st.spinner(
                "Regenerating ML recommendations..."
            ):
                request_ml_recommendations(
                    settings=settings,
                    dataset_profile=dataset_profile,
                    business_context=business_context,
                    additional_request=additional_request or None,
                    append_to_existing=False,
                )

    generation_message = st.session_state.get(
        "ml_generation_message"
    )

    if generation_message:
        st.success(generation_message)

    recommendations = st.session_state.get(
        "ml_recommendations",
        [],
    )

    if not recommendations:
        st.info(
            "Select **Suggest ML Models** to generate recommendations."
        )
        return

    dataset_observation = st.session_state.get(
        "ml_dataset_observation"
    )

    if dataset_observation:
        st.markdown("#### AI Dataset Observation")
        st.write(dataset_observation)

    cautions = st.session_state.get(
        "ml_cautions",
        [],
    )

    if cautions:
        with st.expander(
            "Dataset-level modelling cautions",
            expanded=False,
        ):
            for caution in cautions:
                st.warning(caution)

    st.markdown("## Review and Select")

    for index, recommendation in enumerate(
        recommendations
    ):
        display_ml_recommendation_card(
            recommendation=recommendation,
            recommendation_index=index,
            file_signature=file_signature,
        )

    selected_recommendation = st.session_state.get(
        "selected_ml_recommendation"
    )

    if selected_recommendation:
        st.success(
            "A recommendation has been selected. "
            "The next step will build and evaluate the model."
        )
    else:
        st.info(
            "Select one recommendation before model building."
        )