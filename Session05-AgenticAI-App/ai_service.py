"""
OpenAI Service
==============

Provides a controlled interface between the Streamlit application and the
OpenAI API.

Responsibilities:
- Generate structured chart recommendations from a dataset profile.
- Generate structured business insights from calculated chart data.

The complete uploaded dataset is not sent to OpenAI. Only:
- Dataset metadata and summary statistics.
- User-provided business context.
- Aggregated or filtered data used to create approved charts.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from openai import (
    APIConnectionError,
    APIStatusError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from ai_models import (
    ChartInsightReport,
    ChartRecommendationSet,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_BUSINESS_CONTEXT_LENGTH = 4_000
MAX_ADDITIONAL_REQUEST_LENGTH = 2_000
MAX_CHART_DATA_ROWS = 200


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class AIServiceError(RuntimeError):
    """
    Raised when the application cannot obtain a usable response from OpenAI.

    A custom exception prevents OpenAI-specific details from spreading into
    the Streamlit user-interface code.
    """


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _clean_text(
    value: str,
    maximum_length: int,
) -> str:
    """
    Remove unnecessary whitespace and enforce a prompt-length limit.
    """

    cleaned_value = " ".join(value.split())
    return cleaned_value[:maximum_length]


def _create_client(api_key: str) -> OpenAI:
    """
    Create a consistently configured OpenAI client.
    """

    if not api_key.strip():
        raise AIServiceError(
            "The OpenAI API key has not been configured."
        )

    return OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=2,
    )


def _handle_openai_error(error: Exception) -> AIServiceError:
    """
    Convert OpenAI and validation exceptions into user-friendly errors.
    """

    if isinstance(error, RateLimitError):
        return AIServiceError(
            "The OpenAI API rate limit or usage limit was reached."
        )

    if isinstance(error, APIConnectionError):
        return AIServiceError(
            "The application could not connect to the OpenAI API."
        )

    if isinstance(error, APIStatusError):
        return AIServiceError(
            "OpenAI returned an API error "
            f"(status code {error.status_code})."
        )

    if isinstance(error, ValidationError):
        return AIServiceError(
            "The AI response did not match the required format."
        )

    if isinstance(error, AIServiceError):
        return error

    return AIServiceError(
        "An unexpected error occurred while communicating with OpenAI."
    )


# ---------------------------------------------------------------------------
# Chart recommendation prompts
# ---------------------------------------------------------------------------

CHART_RECOMMENDATION_SYSTEM_PROMPT = """
You are an experienced marketing analytics consultant.

Your task is to recommend useful charts for an uploaded CSV dataset.

Follow these rules carefully:

1. Recommend between three and six charts.
2. Prioritise marketing and commercial questions when supported by the data.
3. Use only exact column names supplied in the dataset profile.
4. Never invent a column, metric or calculated field.
5. Avoid identifier columns unless counting records is genuinely useful.
6. Match chart types to the detected data types.
7. Use aggregation="none" for row-level scatter plots, histograms and box plots.
8. For aggregated charts, clearly identify the aggregation.
9. Prefer charts that can support decisions rather than decorative charts.
10. Do not imply causation from observational data.
11. Mention material data-quality or interpretation concerns.
12. Keep explanations concise and understandable to business managers.

Supported chart types:
- bar
- line
- scatter
- histogram
- box
- heatmap
- funnel
- pie

Supported aggregations:
- none
- count
- sum
- mean
- median
- minimum
- maximum
""".strip()


def _build_chart_request(
    dataset_profile: dict[str, Any],
    business_context: str,
    additional_request: str | None = None,
) -> str:
    """
    Construct the request used for chart recommendations.
    """

    cleaned_context = _clean_text(
        business_context,
        MAX_BUSINESS_CONTEXT_LENGTH,
    )

    cleaned_additional_request = _clean_text(
        additional_request or "",
        MAX_ADDITIONAL_REQUEST_LENGTH,
    )

    request_sections = [
        "DATASET PROFILE",
        json.dumps(
            dataset_profile,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        "",
        "USER'S BUSINESS DESCRIPTION",
        cleaned_context
        or (
            "No business description was provided. Infer likely business "
            "questions cautiously from the available columns."
        ),
    ]

    if cleaned_additional_request:
        request_sections.extend(
            [
                "",
                "ADDITIONAL USER REQUEST",
                cleaned_additional_request,
                "",
                (
                    "Use the additional request to guide the recommendations "
                    "while obeying all column constraints."
                ),
            ]
        )

    request_sections.extend(
        [
            "",
            "OUTPUT REQUIREMENT",
            (
                "Return a structured set of useful chart recommendations. "
                "Use exact CSV column names."
            ),
        ]
    )

    return "\n".join(request_sections)


def _validate_column_references(
    recommendation_set: ChartRecommendationSet,
    dataset_profile: dict[str, Any],
) -> None:
    """
    Confirm that every AI-selected column exists in the uploaded CSV.
    """

    valid_columns = {
        str(column["name"])
        for column in dataset_profile.get("columns", [])
    }

    if not valid_columns:
        raise AIServiceError(
            "The dataset profile does not contain any usable columns."
        )

    invalid_references: list[str] = []

    for recommendation in recommendation_set.recommendations:
        selected_columns = {
            "x_column": recommendation.x_column,
            "y_column": recommendation.y_column,
            "color_column": recommendation.color_column,
        }

        for field_name, column_name in selected_columns.items():
            if (
                column_name is not None
                and column_name not in valid_columns
            ):
                invalid_references.append(
                    (
                        f"Recommendation "
                        f"{recommendation.recommendation_id}: "
                        f"{field_name} refers to unknown column "
                        f"'{column_name}'."
                    )
                )

    if invalid_references:
        raise AIServiceError(
            "The AI returned invalid column references. "
            + " ".join(invalid_references)
        )


# ---------------------------------------------------------------------------
# Chart recommendation service
# ---------------------------------------------------------------------------

def generate_chart_recommendations(
    *,
    api_key: str,
    model: str,
    dataset_profile: dict[str, Any],
    business_context: str,
    additional_request: str | None = None,
) -> ChartRecommendationSet:
    """
    Ask OpenAI to recommend charts for the uploaded dataset.
    """

    if not model.strip():
        raise AIServiceError(
            "The OpenAI model has not been configured."
        )

    if not dataset_profile.get("columns"):
        raise AIServiceError(
            "The dataset profile contains no columns."
        )

    client = _create_client(api_key)

    user_request = _build_chart_request(
        dataset_profile=dataset_profile,
        business_context=business_context,
        additional_request=additional_request,
    )

    try:
        response = client.responses.parse(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": CHART_RECOMMENDATION_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_request,
                },
            ],
            text_format=ChartRecommendationSet,
        )

        parsed_response = response.output_parsed

        if parsed_response is None:
            raise AIServiceError(
                "OpenAI returned a response that could not be parsed."
            )

        _validate_column_references(
            recommendation_set=parsed_response,
            dataset_profile=dataset_profile,
        )

        return parsed_response

    except Exception as error:
        raise _handle_openai_error(error) from error


# ---------------------------------------------------------------------------
# Chart insight prompts
# ---------------------------------------------------------------------------

CHART_INSIGHT_SYSTEM_PROMPT = """
You are a senior marketing analytics consultant.

Analyse calculated data underlying charts and explain the findings to business
managers.

Follow these rules:

1. Base every observed pattern only on the supplied calculated chart data.
2. Include useful numbers when the data supports them.
3. Do not claim to have visually inspected an image.
4. Separate direct observations from possible explanations.
5. Do not imply causation from observational data.
6. Do not invent missing information, benchmarks or business context.
7. Point out small samples, missing values and other limitations.
8. Focus on marketing and commercial implications where relevant.
9. Avoid generic statements that could apply to any dataset.
10. Provide concise, practical recommendations for further investigation.
11. Produce one chart insight entry for every supplied chart.
12. Use the exact chart titles supplied in the input.
""".strip()


def _serialise_dataframe(
    dataframe: pd.DataFrame,
) -> dict[str, Any]:
    """
    Convert calculated chart data into a compact JSON-compatible structure.

    The record count is retained even when only a sample is sent.
    """

    limited_dataframe = dataframe.head(
        MAX_CHART_DATA_ROWS
    ).copy()

    records = json.loads(
        limited_dataframe.to_json(
            orient="records",
            date_format="iso",
        )
    )

    numeric_summary: dict[str, Any] = {}

    numeric_columns = limited_dataframe.select_dtypes(
        include="number"
    ).columns

    for column in numeric_columns:
        series = pd.to_numeric(
            limited_dataframe[column],
            errors="coerce",
        ).dropna()

        if series.empty:
            continue

        numeric_summary[str(column)] = {
            "count": int(series.count()),
            "minimum": float(series.min()),
            "maximum": float(series.max()),
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "sum": round(float(series.sum()), 4),
        }

    return {
        "total_calculated_rows": int(len(dataframe)),
        "rows_supplied": int(len(limited_dataframe)),
        "columns": [
            str(column)
            for column in limited_dataframe.columns
        ],
        "numeric_summary": numeric_summary,
        "records": records,
    }


def _build_chart_insight_request(
    *,
    chart_results: list[dict[str, Any]],
    business_context: str,
) -> str:
    """
    Construct the request used to analyse generated charts.
    """

    if not chart_results:
        raise AIServiceError(
            "No generated charts are available for analysis."
        )

    cleaned_context = _clean_text(
        business_context,
        MAX_BUSINESS_CONTEXT_LENGTH,
    )

    chart_payloads: list[dict[str, Any]] = []

    for chart_number, chart_result in enumerate(
        chart_results,
        start=1,
    ):
        recommendation = chart_result.get(
            "recommendation",
            {},
        )

        analysis_data = chart_result.get(
            "analysis_data"
        )

        if not isinstance(
            analysis_data,
            pd.DataFrame,
        ):
            raise AIServiceError(
                "The generated chart data is not available "
                "in the expected format."
            )

        chart_payloads.append(
            {
                "chart_number": chart_number,
                "title": recommendation.get(
                    "title",
                    f"Chart {chart_number}",
                ),
                "business_question": recommendation.get(
                    "business_question",
                    "",
                ),
                "chart_type": recommendation.get(
                    "chart_type",
                    "",
                ),
                "x_column": recommendation.get(
                    "x_column"
                ),
                "y_column": recommendation.get(
                    "y_column"
                ),
                "color_column": recommendation.get(
                    "color_column"
                ),
                "aggregation": recommendation.get(
                    "aggregation",
                    "",
                ),
                "transformation": chart_result.get(
                    "transformation_note",
                    "",
                ),
                "calculated_data": _serialise_dataframe(
                    analysis_data
                ),
            }
        )

    request_payload = {
        "business_context": (
            cleaned_context
            or "No additional business context was provided."
        ),
        "charts": chart_payloads,
    }

    return "\n".join(
        [
            "ANALYTICAL INPUT",
            json.dumps(
                request_payload,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            "",
            "OUTPUT REQUIREMENT",
            (
                "Return a structured management-oriented insight report. "
                "Analyse every supplied chart and use its exact title."
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Chart insight service
# ---------------------------------------------------------------------------

def generate_chart_insights(
    *,
    api_key: str,
    model: str,
    chart_results: list[dict[str, Any]],
    business_context: str,
) -> ChartInsightReport:
    """
    Ask OpenAI to interpret the calculated data behind generated charts.
    """

    if not model.strip():
        raise AIServiceError(
            "The OpenAI model has not been configured."
        )

    client = _create_client(api_key)

    user_request = _build_chart_insight_request(
        chart_results=chart_results,
        business_context=business_context,
    )

    try:
        response = client.responses.parse(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": CHART_INSIGHT_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_request,
                },
            ],
            text_format=ChartInsightReport,
        )

        parsed_response = response.output_parsed

        if parsed_response is None:
            raise AIServiceError(
                "OpenAI returned chart insights that "
                "could not be parsed."
            )

        expected_titles = {
            str(
                chart_result.get(
                    "recommendation",
                    {},
                ).get(
                    "title",
                    "",
                )
            )
            for chart_result in chart_results
        }

        returned_titles = {
            insight.chart_title
            for insight in parsed_response.chart_insights
        }

        missing_titles = expected_titles.difference(
            returned_titles
        )

        if missing_titles:
            raise AIServiceError(
                "The AI did not analyse every generated chart."
            )

        return parsed_response

    except Exception as error:
        raise _handle_openai_error(error) from error