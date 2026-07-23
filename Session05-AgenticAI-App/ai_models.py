"""
Structured AI Response Models
=============================

Defines validated response structures returned by the OpenAI API.

These models ensure that:
- Required fields are present.
- Only supported chart types and aggregations are used.
- Chart recommendations follow a predictable structure.
- Chart narratives separate observations from interpretations.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Supported chart options
# ---------------------------------------------------------------------------

ChartType = Literal[
    "bar",
    "line",
    "scatter",
    "histogram",
    "box",
    "heatmap",
    "funnel",
    "pie",
]

AggregationType = Literal[
    "none",
    "count",
    "sum",
    "mean",
    "median",
    "minimum",
    "maximum",
]


# ---------------------------------------------------------------------------
# Chart recommendation models
# ---------------------------------------------------------------------------

class ChartRecommendation(BaseModel):
    """One chart proposed by the AI agent."""

    recommendation_id: int = Field(
        description="Sequential recommendation number beginning with 1."
    )

    title: str = Field(
        description="Short, business-friendly title for the chart."
    )

    business_question: str = Field(
        description="The business question this chart attempts to answer."
    )

    chart_type: ChartType = Field(
        description="One supported chart type."
    )

    x_column: str | None = Field(
        description=(
            "Exact CSV column name for the x-axis, "
            "or null when not required."
        )
    )

    y_column: str | None = Field(
        description=(
            "Exact CSV column name for the y-axis, "
            "or null when not required."
        )
    )

    color_column: str | None = Field(
        description=(
            "Exact CSV column used for colour or grouping, "
            "or null when not required."
        )
    )

    aggregation: AggregationType = Field(
        description=(
            "Aggregation applied to the y-column. "
            "Use 'none' for individual observations."
        )
    )

    rationale: str = Field(
        description=(
            "Concise explanation of why the chart may reveal "
            "a useful business insight."
        )
    )


class ChartRecommendationSet(BaseModel):
    """Complete response containing several chart recommendations."""

    dataset_observation: str = Field(
        description=(
            "Brief overall observation about the dataset "
            "and its likely marketing relevance."
        )
    )

    recommendations: list[ChartRecommendation] = Field(
        min_length=3,
        max_length=6,
        description="Between three and six useful chart recommendations.",
    )

    cautions: list[str] = Field(
        description=(
            "Important data-quality or interpretation cautions. "
            "Return an empty list when none are material."
        )
    )


# ---------------------------------------------------------------------------
# Chart narrative models
# ---------------------------------------------------------------------------

class IndividualChartInsight(BaseModel):
    """Narrative analysis of one generated chart."""

    chart_title: str = Field(
        description="Exact title of the chart being analysed."
    )

    observed_patterns: list[str] = Field(
        min_length=1,
        max_length=5,
        description=(
            "Patterns directly supported by the calculated chart data."
        ),
    )

    possible_interpretations: list[str] = Field(
        max_length=4,
        description=(
            "Plausible explanations presented cautiously. "
            "Return an empty list when interpretation would be speculative."
        ),
    )

    marketing_implications: list[str] = Field(
        max_length=4,
        description=(
            "Potential marketing or commercial implications."
        ),
    )

    follow_up_questions: list[str] = Field(
        max_length=3,
        description=(
            "Useful questions for deeper investigation."
        ),
    )


class ChartInsightReport(BaseModel):
    """Complete management-oriented narrative for generated charts."""

    executive_summary: str = Field(
        description=(
            "Concise summary of the most important findings "
            "across all approved charts."
        )
    )

    chart_insights: list[IndividualChartInsight] = Field(
        min_length=1,
        description="One analysis for each generated chart.",
    )

    overall_cautions: list[str] = Field(
        description=(
            "Important limitations, data-quality issues or cautions "
            "that apply across the analysis."
        )
    )

    recommended_actions: list[str] = Field(
        max_length=5,
        description=(
            "Practical next analytical or marketing actions."
        ),
    )