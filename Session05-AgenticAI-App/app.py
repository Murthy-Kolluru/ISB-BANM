"""
Agentic AI Marketing Analytics App
==================================

Main Streamlit application.

Current capabilities:
- Upload and validate a CSV file.
- Accept a short business description.
- Profile the uploaded dataset.

Tab 1:
- Generate AI-supported chart recommendations.
- Request additional chart recommendations.
- Approve and generate selected charts.
- Analyse calculated chart data.
- Produce a management-oriented narrative.

Tab 2:
- Generate AI-supported machine-learning recommendations.
- Request alternative ML use cases.
- Select one recommendation.
- Choose the recommended model or an approved alternative.
- Build and evaluate classification, regression or clustering models.
- Display test-set performance and diagnostic outputs.
"""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from typing import Any

import pandas as pd
import streamlit as st

from ai_models import ChartInsightReport
from ai_service import (
    AIServiceError,
    generate_chart_insights,
    generate_chart_recommendations,
)
from chart_builder import ChartBuildError, build_chart
from chart_insight_ui import display_chart_insight_report
from config import AppSettings, get_settings
from data_profiler import profile_dataframe
from ml_recommendation_ui import display_ml_recommendation_workflow
from ml_result_ui import display_model_building_workflow


# ---------------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------------

APP_TITLE = "Agentic AI Marketing Analyst"
APP_ICON = "📊"
MAX_STORED_CHART_RECOMMENDATIONS = 12


def configure_page() -> None:
    """Configure the browser tab, page layout and sidebar."""

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout="wide",
        initial_sidebar_state="expanded",
    )


# ---------------------------------------------------------------------------
# Data loading and profiling
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Read an uploaded CSV file into a pandas DataFrame.

    UTF-8 is attempted first. Latin-1 is used as a fallback for CSV files
    exported from some Windows applications.

    Parameters
    ----------
    file_bytes:
        Raw bytes from the uploaded CSV file.

    Returns
    -------
    pandas.DataFrame
        Cleaned tabular dataset.

    Raises
    ------
    ValueError
        If the file cannot be interpreted as a usable CSV.
    """

    try:
        dataframe = pd.read_csv(
            BytesIO(file_bytes)
        )

    except UnicodeDecodeError:
        try:
            dataframe = pd.read_csv(
                BytesIO(file_bytes),
                encoding="latin-1",
            )

        except Exception as error:
            raise ValueError(
                "The CSV could not be read using UTF-8 or Latin-1 encoding."
            ) from error

    except Exception as error:
        raise ValueError(
            "The uploaded file could not be read as a CSV."
        ) from error

    # Remove completely empty rows and columns.
    dataframe = dataframe.dropna(
        axis="index",
        how="all",
    )

    dataframe = dataframe.dropna(
        axis="columns",
        how="all",
    )

    if dataframe.empty:
        raise ValueError(
            "The uploaded CSV does not contain any data."
        )

    if len(dataframe.columns) < 2:
        raise ValueError(
            "The CSV must contain at least two columns."
        )

    # Remove accidental leading or trailing spaces from column names.
    dataframe.columns = [
        str(column_name).strip()
        for column_name in dataframe.columns
    ]

    duplicate_column_names = dataframe.columns[
        dataframe.columns.duplicated()
    ].tolist()

    if duplicate_column_names:
        duplicate_names = ", ".join(
            sorted(
                set(
                    duplicate_column_names
                )
            )
        )

        raise ValueError(
            "The CSV contains duplicate column names: "
            f"{duplicate_names}. Please rename them before uploading."
        )

    return dataframe


@st.cache_data(show_spinner=False)
def create_dataset_profile(
    dataframe: pd.DataFrame,
) -> dict[str, Any]:
    """
    Create and cache the structured dataset profile.

    Caching prevents repeated profiling whenever a Streamlit interaction
    causes the application to rerun.
    """

    return profile_dataframe(
        dataframe
    )


def calculate_file_signature(
    file_bytes: bytes,
) -> str:
    """
    Create a stable identifier for the uploaded dataset.

    The signature prevents results from one CSV file being accidentally
    reused with another CSV file.
    """

    return sha256(
        file_bytes
    ).hexdigest()


# ---------------------------------------------------------------------------
# Session-state management
# ---------------------------------------------------------------------------

def reset_dataset_specific_state() -> None:
    """
    Remove analytical results belonging to a previously uploaded dataset.
    """

    dataset_specific_keys = {
        # Chart workflow
        "chart_recommendations",
        "chart_dataset_observation",
        "chart_cautions",
        "approved_chart_indices",
        "chart_generation_message",
        "generated_charts",
        "chart_insight_report",

        # Machine-learning workflow
        "ml_recommendations",
        "ml_dataset_observation",
        "ml_cautions",
        "ml_generation_message",
        "selected_ml_recommendation",
        "trained_ml_result",
        "trained_ml_configuration",
        "ml_insight_report",
    }

    for key in dataset_specific_keys:
        st.session_state.pop(
            key,
            None,
        )

    # Clear dynamically generated widget values.
    dynamic_prefixes = (
        "chart_approved_",
        "chart_request_",
        "suggest_charts_",
        "add_charts_",
        "regenerate_charts_",
        "generate_approved_charts_",
        "analyse_generated_charts_",
        "ml_request_",
        "suggest_ml_models_",
        "add_ml_models_",
        "regenerate_ml_models_",
        "select_ml_recommendation_",
        "approved_ml_model_",
        "build_ml_model_",
        "analyse_ml_results_",
    )

    dynamic_keys = [
        key
        for key in st.session_state
        if key.startswith(
            dynamic_prefixes
        )
    ]

    for key in dynamic_keys:
        st.session_state.pop(
            key,
            None,
        )


def synchronise_dataset_state(
    file_signature: str,
) -> None:
    """
    Detect whether the user uploaded a different dataset.

    If the file changes, all dataset-specific results are cleared.
    """

    previous_signature = st.session_state.get(
        "dataset_signature"
    )

    if previous_signature != file_signature:
        reset_dataset_specific_state()

        st.session_state[
            "dataset_signature"
        ] = file_signature


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def display_sidebar(
    settings: AppSettings,
) -> tuple[Any | None, str]:
    """
    Display the CSV uploader, business context and AI configuration status.

    Returns
    -------
    tuple
        Uploaded file object and the user's business description.
    """

    with st.sidebar:
        st.header("Dataset")

        uploaded_file = st.file_uploader(
            "Upload a CSV file",
            type=["csv"],
            help=(
                "Upload one clean tabular CSV with column names "
                "in the first row."
            ),
        )

        business_context = st.text_area(
            "Briefly describe the dataset",
            placeholder=(
                "Example: This contains customer campaign data. "
                "We want to understand conversion and customer value."
            ),
            height=150,
        )

        st.caption(
            "The description helps the AI provide relevant "
            "marketing-oriented recommendations."
        )

        st.divider()
        st.subheader("AI Configuration")

        if settings.openai_api_key:
            st.success(
                "OpenAI API key configured"
            )
        else:
            st.warning(
                "OpenAI API key not configured"
            )

        st.caption(
            f"Model: `{settings.openai_model}`"
        )

    return (
        uploaded_file,
        business_context.strip(),
    )


# ---------------------------------------------------------------------------
# Dataset overview
# ---------------------------------------------------------------------------

def display_dataset_overview(
    dataframe: pd.DataFrame,
    dataset_profile: dict[str, Any],
) -> None:
    """Display dataset size, quality indicators and sample rows."""

    summary = dataset_profile[
        "dataset_summary"
    ]

    st.subheader(
        "Dataset Overview"
    )

    metric_columns = st.columns(
        4
    )

    metric_columns[0].metric(
        "Rows",
        f"{summary['row_count']:,}",
    )

    metric_columns[1].metric(
        "Columns",
        f"{summary['column_count']:,}",
    )

    metric_columns[2].metric(
        "Missing Cells",
        f"{summary['missing_cell_count']:,}",
    )

    metric_columns[3].metric(
        "Duplicate Rows",
        f"{summary['duplicate_row_count']:,}",
    )

    st.markdown(
        "#### Data Preview"
    )

    st.dataframe(
        dataframe.head(20),
        use_container_width=True,
        hide_index=True,
    )


def display_profile_warnings(
    dataset_profile: dict[str, Any],
) -> None:
    """Display important data-quality warnings."""

    warnings = dataset_profile.get(
        "warnings",
        [],
    )

    if not warnings:
        st.success(
            "No major data-quality warnings were detected."
        )
        return

    for warning in warnings:
        st.warning(
            warning
        )


def create_column_profile_table(
    dataset_profile: dict[str, Any],
) -> pd.DataFrame:
    """Convert the detailed dataset profile into a readable table."""

    profile_rows: list[
        dict[str, Any]
    ] = []

    for column in dataset_profile[
        "columns"
    ]:
        profile_rows.append(
            {
                "Column": column["name"],
                "Detected Type": column[
                    "semantic_type"
                ].title(),
                "Original Type": column[
                    "pandas_type"
                ],
                "Missing": column[
                    "missing_count"
                ],
                "Missing %": column[
                    "missing_percentage"
                ],
                "Unique Values": column[
                    "unique_count"
                ],
                "Example Values": ", ".join(
                    str(value)
                    for value in column[
                        "sample_values"
                    ]
                ),
            }
        )

    return pd.DataFrame(
        profile_rows
    )


def display_column_profile(
    dataset_profile: dict[str, Any],
) -> None:
    """Display detected column types and representative values."""

    with st.expander(
        "View detected column profile",
        expanded=False,
    ):
        profile_table = create_column_profile_table(
            dataset_profile
        )

        st.dataframe(
            profile_table,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "These detected types guide the chart and "
            "machine-learning recommendations."
        )


# ---------------------------------------------------------------------------
# Chart recommendation helpers
# ---------------------------------------------------------------------------

def chart_identity(
    recommendation: dict[str, Any],
) -> tuple[Any, ...]:
    """Create a comparable identity for a chart recommendation."""

    return (
        recommendation.get(
            "chart_type"
        ),
        recommendation.get(
            "x_column"
        ),
        recommendation.get(
            "y_column"
        ),
        recommendation.get(
            "color_column"
        ),
        recommendation.get(
            "aggregation"
        ),
    )


def merge_chart_recommendations(
    existing_recommendations: list[
        dict[str, Any]
    ],
    new_recommendations: list[
        dict[str, Any]
    ],
) -> list[dict[str, Any]]:
    """Add new recommendations while avoiding duplicates."""

    combined_recommendations = [
        recommendation.copy()
        for recommendation in existing_recommendations
    ]

    existing_identities = {
        chart_identity(
            recommendation
        )
        for recommendation in combined_recommendations
    }

    for recommendation in new_recommendations:
        identity = chart_identity(
            recommendation
        )

        if identity not in existing_identities:
            combined_recommendations.append(
                recommendation.copy()
            )

            existing_identities.add(
                identity
            )

        if (
            len(combined_recommendations)
            >= MAX_STORED_CHART_RECOMMENDATIONS
        ):
            break

    for index, recommendation in enumerate(
        combined_recommendations,
        start=1,
    ):
        recommendation[
            "recommendation_id"
        ] = index

    return combined_recommendations


def clear_chart_approval_widgets() -> None:
    """Clear chart approvals, generated charts and chart narratives."""

    approval_keys = [
        key
        for key in st.session_state
        if key.startswith(
            "chart_approved_"
        )
    ]

    for key in approval_keys:
        st.session_state.pop(
            key,
            None,
        )

    st.session_state[
        "approved_chart_indices"
    ] = []

    st.session_state.pop(
        "generated_charts",
        None,
    )

    st.session_state.pop(
        "chart_insight_report",
        None,
    )


def request_chart_recommendations(
    *,
    settings: AppSettings,
    dataset_profile: dict[str, Any],
    business_context: str,
    additional_request: str | None,
    append_to_existing: bool,
) -> bool:
    """Call OpenAI and store validated chart recommendations."""

    if not settings.openai_api_key:
        st.error(
            "The OpenAI API key is missing. "
            "Add it to the local `.env` file."
        )
        return False

    try:
        recommendation_set = generate_chart_recommendations(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            dataset_profile=dataset_profile,
            business_context=business_context,
            additional_request=additional_request,
        )

    except AIServiceError as error:
        st.error(
            str(error)
        )
        return False

    new_recommendations = [
        recommendation.model_dump()
        for recommendation in recommendation_set.recommendations
    ]

    existing_recommendations = st.session_state.get(
        "chart_recommendations",
        [],
    )

    if append_to_existing:
        final_recommendations = merge_chart_recommendations(
            existing_recommendations,
            new_recommendations,
        )

        number_added = (
            len(final_recommendations)
            - len(existing_recommendations)
        )

        st.session_state[
            "chart_generation_message"
        ] = (
            f"Added {number_added} new chart recommendation"
            f"{'' if number_added == 1 else 's'}."
        )

    else:
        clear_chart_approval_widgets()

        final_recommendations = new_recommendations

        st.session_state[
            "chart_generation_message"
        ] = (
            f"Generated {len(final_recommendations)} "
            "chart recommendations."
        )

    st.session_state[
        "chart_recommendations"
    ] = final_recommendations

    st.session_state[
        "chart_dataset_observation"
    ] = recommendation_set.dataset_observation

    st.session_state[
        "chart_cautions"
    ] = recommendation_set.cautions

    st.session_state.pop(
        "generated_charts",
        None,
    )

    st.session_state.pop(
        "chart_insight_report",
        None,
    )

    return True


def display_recommendation_card(
    recommendation: dict[str, Any],
    recommendation_index: int,
    file_signature: str,
) -> bool:
    """Display one chart recommendation and its approval checkbox."""

    title = recommendation.get(
        "title",
        f"Chart {recommendation_index + 1}",
    )

    with st.container(
        border=True
    ):
        st.markdown(
            f"#### {recommendation_index + 1}. {title}"
        )

        st.write(
            f"**Business question:** "
            f"{recommendation.get('business_question', '')}"
        )

        detail_columns = st.columns(
            5
        )

        detail_columns[0].markdown(
            f"**Chart**  \n"
            f"{str(recommendation.get('chart_type', '')).title()}"
        )

        detail_columns[1].markdown(
            f"**X-axis**  \n"
            f"{recommendation.get('x_column') or 'Not required'}"
        )

        detail_columns[2].markdown(
            f"**Y-axis**  \n"
            f"{recommendation.get('y_column') or 'Not required'}"
        )

        detail_columns[3].markdown(
            f"**Colour/Group**  \n"
            f"{recommendation.get('color_column') or 'None'}"
        )

        detail_columns[4].markdown(
            f"**Aggregation**  \n"
            f"{str(recommendation.get('aggregation', '')).title()}"
        )

        st.write(
            f"**Why it may be useful:** "
            f"{recommendation.get('rationale', '')}"
        )

        approved = st.checkbox(
            "Approve this chart",
            key=(
                f"chart_approved_"
                f"{file_signature}_"
                f"{recommendation_index}"
            ),
        )

    return approved


# ---------------------------------------------------------------------------
# Chart generation and narrative
# ---------------------------------------------------------------------------

def generate_approved_charts(
    dataframe: pd.DataFrame,
    recommendations: list[
        dict[str, Any]
    ],
    approved_indices: list[int],
) -> None:
    """Build and store all approved charts."""

    st.session_state.pop(
        "chart_insight_report",
        None,
    )

    generated_charts: list[
        dict[str, Any]
    ] = []

    chart_errors: list[str] = []

    for index in approved_indices:
        recommendation = recommendations[
            index
        ]

        try:
            result = build_chart(
                dataframe=dataframe,
                recommendation=recommendation,
            )

            generated_charts.append(
                {
                    "recommendation": recommendation,
                    "figure": result.figure,
                    "analysis_data": result.analysis_data,
                    "transformation_note": (
                        result.transformation_note
                    ),
                }
            )

        except ChartBuildError as error:
            chart_errors.append(
                f"{recommendation.get('title', 'Chart')}: {error}"
            )

        except Exception as error:
            chart_errors.append(
                f"{recommendation.get('title', 'Chart')}: "
                f"Unexpected error: {error}"
            )

    st.session_state[
        "generated_charts"
    ] = generated_charts

    if generated_charts:
        st.success(
            f"Generated {len(generated_charts)} chart"
            f"{'' if len(generated_charts) == 1 else 's'}."
        )

    for error_message in chart_errors:
        st.error(
            error_message
        )


def display_generated_charts(
    *,
    settings: AppSettings,
    business_context: str,
    file_signature: str,
) -> None:
    """Display generated charts and AI-supported narrative analysis."""

    generated_charts = st.session_state.get(
        "generated_charts",
        [],
    )

    if not generated_charts:
        return

    st.divider()
    st.markdown(
        "## Generated Charts"
    )

    for chart_number, chart_result in enumerate(
        generated_charts,
        start=1,
    ):
        recommendation = chart_result[
            "recommendation"
        ]

        st.markdown(
            f"### {chart_number}. "
            f"{recommendation.get('title', 'Chart')}"
        )

        st.plotly_chart(
            chart_result[
                "figure"
            ],
            use_container_width=True,
            key=(
                f"generated_chart_"
                f"{file_signature}_"
                f"{chart_number}"
            ),
        )

        st.caption(
            chart_result[
                "transformation_note"
            ]
        )

        with st.expander(
            "View data used for this chart",
            expanded=False,
        ):
            st.dataframe(
                chart_result[
                    "analysis_data"
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    st.markdown(
        "## Narrative Analysis"
    )

    st.write(
        "The AI analyses the calculated values behind the charts "
        "and explains the findings in business language."
    )

    analyse_clicked = st.button(
        "Analyse Generated Charts",
        type="primary",
        key=(
            f"analyse_generated_charts_"
            f"{file_signature}"
        ),
        disabled=not bool(
            settings.openai_api_key
        ),
    )

    if not settings.openai_api_key:
        st.warning(
            "Configure the OpenAI API key before generating insights."
        )

    if analyse_clicked:
        with st.spinner(
            "Analysing the calculated chart data..."
        ):
            try:
                insight_report = generate_chart_insights(
                    api_key=(
                        settings.openai_api_key
                        or ""
                    ),
                    model=settings.openai_model,
                    chart_results=generated_charts,
                    business_context=business_context,
                )

                st.session_state[
                    "chart_insight_report"
                ] = insight_report.model_dump()

            except AIServiceError as error:
                st.error(
                    str(error)
                )

            except Exception as error:
                st.error(
                    "An unexpected error occurred while analysing the charts."
                )

                st.exception(
                    error
                )

    stored_report = st.session_state.get(
        "chart_insight_report"
    )

    if stored_report:
        try:
            validated_report = (
                ChartInsightReport.model_validate(
                    stored_report
                )
            )

            display_chart_insight_report(
                validated_report
            )

        except Exception as error:
            st.warning(
                "The stored chart analysis could not be displayed."
            )

            st.exception(
                error
            )


# ---------------------------------------------------------------------------
# Tab 1: Charts and insights
# ---------------------------------------------------------------------------

def display_chart_recommendation_tab(
    *,
    settings: AppSettings,
    dataframe: pd.DataFrame,
    dataset_profile: dict[str, Any],
    business_context: str,
    file_signature: str,
) -> None:
    """Display the complete chart workflow."""

    st.subheader(
        "AI Chart Recommendations"
    )

    st.write(
        "The AI reviews the dataset profile and proposes charts "
        "that may reveal useful marketing or commercial insights."
    )

    if not business_context:
        st.info(
            "You have not provided a business description. "
            "Recommendations will rely mainly on the column names."
        )

    existing_recommendations = st.session_state.get(
        "chart_recommendations",
        [],
    )

    request_key = (
        f"chart_request_"
        f"{file_signature}"
    )

    additional_request = st.text_area(
        "Ask for specific, additional or different charts",
        placeholder=(
            "Example: Suggest charts focused on customer retention, "
            "campaign profitability or channel conversion."
        ),
        key=request_key,
        height=100,
    ).strip()

    if not existing_recommendations:
        generate_clicked = st.button(
            "Suggest Charts",
            type="primary",
            key=(
                f"suggest_charts_"
                f"{file_signature}"
            ),
        )

        if generate_clicked:
            with st.spinner(
                "Reviewing the dataset and preparing recommendations..."
            ):
                request_chart_recommendations(
                    settings=settings,
                    dataset_profile=dataset_profile,
                    business_context=business_context,
                    additional_request=(
                        additional_request
                        or None
                    ),
                    append_to_existing=False,
                )

    else:
        button_columns = st.columns(
            2
        )

        add_clicked = button_columns[
            0
        ].button(
            "Add Requested Charts",
            type="primary",
            disabled=not bool(
                additional_request
            ),
            key=(
                f"add_charts_"
                f"{file_signature}"
            ),
        )

        regenerate_clicked = button_columns[
            1
        ].button(
            "Regenerate All Recommendations",
            key=(
                f"regenerate_charts_"
                f"{file_signature}"
            ),
        )

        if add_clicked:
            with st.spinner(
                "Preparing additional chart recommendations..."
            ):
                request_chart_recommendations(
                    settings=settings,
                    dataset_profile=dataset_profile,
                    business_context=business_context,
                    additional_request=additional_request,
                    append_to_existing=True,
                )

        if regenerate_clicked:
            with st.spinner(
                "Regenerating chart recommendations..."
            ):
                request_chart_recommendations(
                    settings=settings,
                    dataset_profile=dataset_profile,
                    business_context=business_context,
                    additional_request=(
                        additional_request
                        or None
                    ),
                    append_to_existing=False,
                )

    generation_message = st.session_state.get(
        "chart_generation_message"
    )

    if generation_message:
        st.success(
            generation_message
        )

    recommendations = st.session_state.get(
        "chart_recommendations",
        [],
    )

    if not recommendations:
        st.info(
            "Select **Suggest Charts** to generate recommendations."
        )
        return

    dataset_observation = st.session_state.get(
        "chart_dataset_observation"
    )

    if dataset_observation:
        st.markdown(
            "#### AI Dataset Observation"
        )

        st.write(
            dataset_observation
        )

    cautions = st.session_state.get(
        "chart_cautions",
        [],
    )

    if cautions:
        with st.expander(
            "Analytical cautions",
            expanded=False,
        ):
            for caution in cautions:
                st.warning(
                    caution
                )

    st.markdown(
        "### Review and Approve"
    )

    approved_indices: list[int] = []

    for index, recommendation in enumerate(
        recommendations
    ):
        approved = display_recommendation_card(
            recommendation=recommendation,
            recommendation_index=index,
            file_signature=file_signature,
        )

        if approved:
            approved_indices.append(
                index
            )

    st.session_state[
        "approved_chart_indices"
    ] = approved_indices

    if approved_indices:
        st.success(
            f"{len(approved_indices)} chart"
            f"{'' if len(approved_indices) == 1 else 's'} approved."
        )

        generate_charts_clicked = st.button(
            "Generate Approved Charts",
            type="primary",
            key=(
                f"generate_approved_charts_"
                f"{file_signature}"
            ),
        )

        if generate_charts_clicked:
            with st.spinner(
                "Preparing the approved charts..."
            ):
                generate_approved_charts(
                    dataframe=dataframe,
                    recommendations=recommendations,
                    approved_indices=approved_indices,
                )

    else:
        st.info(
            "Approve at least one recommendation before generating charts."
        )

    display_generated_charts(
        settings=settings,
        business_context=business_context,
        file_signature=file_signature,
    )


# ---------------------------------------------------------------------------
# Tab 2: Machine learning
# ---------------------------------------------------------------------------

def display_machine_learning_tab(
    *,
    settings: AppSettings,
    dataframe: pd.DataFrame,
    dataset_profile: dict[str, Any],
    business_context: str,
    file_signature: str,
) -> None:
    """
    Display the ML recommendation, training, evaluation and narrative workflow.
    """

    display_ml_recommendation_workflow(
        settings=settings,
        dataset_profile=dataset_profile,
        business_context=business_context,
        file_signature=file_signature,
    )

    selected_recommendation = st.session_state.get(
        "selected_ml_recommendation"
    )

    if selected_recommendation:
        display_model_building_workflow(
            settings=settings,
            dataframe=dataframe,
            selected_recommendation=selected_recommendation,
            business_context=business_context,
            file_signature=file_signature,
        )

# ---------------------------------------------------------------------------
# Analysis tabs
# ---------------------------------------------------------------------------

def display_analysis_tabs(
    *,
    settings: AppSettings,
    dataframe: pd.DataFrame,
    dataset_profile: dict[str, Any],
    business_context: str,
    file_signature: str,
) -> None:
    """Display the application's two analytical workflows."""

    charts_tab, models_tab = st.tabs(
        [
            "1. Charts and Insights",
            "2. Machine Learning",
        ]
    )

    with charts_tab:
        display_chart_recommendation_tab(
            settings=settings,
            dataframe=dataframe,
            dataset_profile=dataset_profile,
            business_context=business_context,
            file_signature=file_signature,
        )

    with models_tab:
        display_machine_learning_tab(
            settings=settings,
            dataframe=dataframe,
            dataset_profile=dataset_profile,
            business_context=business_context,
            file_signature=file_signature,
        )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the Streamlit application."""

    configure_page()

    settings = get_settings()

    st.title(
        f"{APP_ICON} {APP_TITLE}"
    )

    st.write(
        "Upload a marketing-related CSV file. The application will "
        "recommend visual analyses and machine-learning models."
    )

    (
        uploaded_file,
        business_context,
    ) = display_sidebar(
        settings
    )

    if uploaded_file is None:
        st.info(
            "Upload a CSV file from the sidebar to begin."
        )
        return

    file_bytes = uploaded_file.getvalue()

    file_signature = calculate_file_signature(
        file_bytes
    )

    synchronise_dataset_state(
        file_signature
    )

    try:
        dataframe = load_csv(
            file_bytes
        )

        dataset_profile = create_dataset_profile(
            dataframe
        )

    except ValueError as error:
        st.error(
            str(error)
        )
        return

    except Exception as error:
        st.error(
            "An unexpected error occurred while profiling the dataset."
        )

        st.exception(
            error
        )
        return

    # Retain important objects across Streamlit reruns.
    st.session_state[
        "dataframe"
    ] = dataframe

    st.session_state[
        "dataset_profile"
    ] = dataset_profile

    st.session_state[
        "business_context"
    ] = business_context

    st.session_state[
        "uploaded_filename"
    ] = uploaded_file.name

    st.success(
        f"Successfully loaded: `{uploaded_file.name}`"
    )

    display_dataset_overview(
        dataframe=dataframe,
        dataset_profile=dataset_profile,
    )

    display_profile_warnings(
        dataset_profile
    )

    display_column_profile(
        dataset_profile
    )

    display_analysis_tabs(
        settings=settings,
        dataframe=dataframe,
        dataset_profile=dataset_profile,
        business_context=business_context,
        file_signature=file_signature,
    )


if __name__ == "__main__":
    main()