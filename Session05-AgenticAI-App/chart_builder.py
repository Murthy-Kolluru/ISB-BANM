"""
Build Plotly charts from approved AI recommendations.

The AI chooses the analytical intent. Python performs the actual filtering,
aggregation and plotting so that every displayed number is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.graph_objects import Figure


SUPPORTED_CHARTS = {
    "bar",
    "line",
    "scatter",
    "histogram",
    "box",
    "heatmap",
    "funnel",
    "pie",
}

SUPPORTED_AGGREGATIONS = {
    "none",
    "count",
    "sum",
    "mean",
    "median",
    "minimum",
    "maximum",
}

AGGREGATION_MAP = {
    "sum": "sum",
    "mean": "mean",
    "median": "median",
    "minimum": "min",
    "maximum": "max",
}

MAX_ANALYSIS_ROWS = 500


class ChartBuildError(ValueError):
    """Raised when an approved chart cannot be created safely."""


@dataclass(frozen=True)
class ChartBuildResult:
    """A completed chart and the values used to create it."""

    figure: Figure
    analysis_data: pd.DataFrame
    transformation_note: str


def _optional_column(value: Any) -> str | None:
    """Return a clean column name or None."""

    if value is None:
        return None

    cleaned = str(value).strip()
    return cleaned or None


def _required_column(
    value: str | None,
    label: str,
    chart_type: str,
) -> str:
    """Validate a chart-specific required column."""

    if value is None:
        raise ChartBuildError(
            f"A {label} is required for the {chart_type} chart."
        )

    return value


def _parse_probable_dates(series: pd.Series) -> pd.Series:
    """
    Parse a text column as dates when its name and values suggest dates.

    Requiring both signals avoids accidentally interpreting ordinary text
    categories as dates.
    """

    if (
        pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_numeric_dtype(series)
    ):
        return series

    column_name = str(series.name).strip().lower()
    date_terms = ("date", "time", "day", "month", "year")

    if not any(term in column_name for term in date_terms):
        return series

    sample = series.dropna().astype(str).head(100)

    if sample.empty:
        return series

    parsed_sample = pd.to_datetime(
        sample,
        errors="coerce",
        format="mixed",
    )

    if parsed_sample.notna().mean() < 0.80:
        return series

    return pd.to_datetime(
        series.astype(str),
        errors="coerce",
        format="mixed",
    )


def _format_figure(
    figure: Figure,
    title: str,
) -> Figure:
    """Apply consistent visual formatting."""

    figure.update_layout(
        title=title,
        template="plotly_white",
        margin={
            "l": 40,
            "r": 30,
            "t": 70,
            "b": 40,
        },
        legend_title_text="",
    )

    return figure


def _validate_recommendation(
    dataframe: pd.DataFrame,
    recommendation: Mapping[str, Any],
) -> tuple[str, str, str | None, str | None, str | None]:
    """Validate chart type, aggregation and referenced columns."""

    chart_type = str(
        recommendation.get("chart_type", "")
    ).strip().lower()

    aggregation = str(
        recommendation.get("aggregation", "none")
    ).strip().lower()

    if chart_type not in SUPPORTED_CHARTS:
        raise ChartBuildError(
            f"Unsupported chart type: {chart_type or 'missing'}."
        )

    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ChartBuildError(
            f"Unsupported aggregation: {aggregation or 'missing'}."
        )

    x_column = _optional_column(
        recommendation.get("x_column")
    )

    y_column = _optional_column(
        recommendation.get("y_column")
    )

    color_column = _optional_column(
        recommendation.get("color_column")
    )

    referenced_columns = {
        column
        for column in (
            x_column,
            y_column,
            color_column,
        )
        if column is not None
    }

    missing_columns = sorted(
        referenced_columns.difference(dataframe.columns)
    )

    if missing_columns:
        raise ChartBuildError(
            "Missing column(s): "
            + ", ".join(missing_columns)
        )

    return (
        chart_type,
        aggregation,
        x_column,
        y_column,
        color_column,
    )


def _aggregate_data(
    dataframe: pd.DataFrame,
    group_columns: list[str],
    y_column: str | None,
    aggregation: str,
) -> tuple[pd.DataFrame, str, str]:
    """Aggregate values for bar, line, pie and funnel charts."""

    data = dataframe.copy()

    # Keep missing categories visible instead of silently dropping them.
    for column in group_columns:
        data[column] = data[column].astype("object").where(
            data[column].notna(),
            "(Missing)",
        )

    if aggregation == "count":
        result = (
            data.groupby(
                group_columns,
                dropna=False,
            )
            .size()
            .reset_index(name="Record_Count")
        )

        return (
            result,
            "Record_Count",
            "Records were counted for each displayed group.",
        )

    if y_column is None:
        raise ChartBuildError(
            "A y-axis column is required for this chart."
        )

    if aggregation == "none":
        result = data.dropna(subset=[y_column])

        return (
            result,
            y_column,
            "Individual records were plotted without aggregation.",
        )

    data[y_column] = pd.to_numeric(
        data[y_column],
        errors="coerce",
    )

    data = data.dropna(subset=[y_column])

    if data.empty:
        raise ChartBuildError(
            f"'{y_column}' contains no usable numeric values."
        )

    result = (
        data.groupby(
            group_columns,
            dropna=False,
        )[y_column]
        .agg(AGGREGATION_MAP[aggregation])
        .reset_index()
    )

    return (
        result,
        y_column,
        f"'{y_column}' was aggregated using {aggregation}.",
    )


def _build_heatmap(
    dataframe: pd.DataFrame,
    title: str,
) -> ChartBuildResult:
    """Build a correlation heatmap from numeric non-ID columns."""

    numeric_data = dataframe.select_dtypes(
        include="number"
    ).copy()

    # Numeric identifiers should not influence correlation analysis.
    usable_columns = [
        column
        for column in numeric_data.columns
        if "id" not in str(column).lower()
    ]

    numeric_data = numeric_data[usable_columns]

    if numeric_data.shape[1] < 2:
        raise ChartBuildError(
            "A heatmap requires at least two usable numeric columns."
        )

    correlations = numeric_data.corr(
        numeric_only=True
    )

    figure = go.Figure(
        data=go.Heatmap(
            z=correlations.values,
            x=correlations.columns.tolist(),
            y=correlations.index.tolist(),
            zmin=-1,
            zmax=1,
            colorbar={
                "title": "Correlation",
            },
            hovertemplate=(
                "X: %{x}<br>"
                "Y: %{y}<br>"
                "Correlation: %{z:.2f}"
                "<extra></extra>"
            ),
        )
    )

    analysis_data = (
        correlations
        .rename_axis("Variable")
        .reset_index()
        .head(MAX_ANALYSIS_ROWS)
    )

    return ChartBuildResult(
        figure=_format_figure(
            figure,
            title,
        ),
        analysis_data=analysis_data,
        transformation_note=(
            "Pearson correlations were calculated across numeric "
            "columns; identifier-like columns were excluded."
        ),
    )


def build_chart(
    dataframe: pd.DataFrame,
    recommendation: Mapping[str, Any],
) -> ChartBuildResult:
    """Create one approved Plotly chart."""

    if dataframe.empty:
        raise ChartBuildError(
            "Cannot build a chart from an empty dataset."
        )

    (
        chart_type,
        aggregation,
        x_column,
        y_column,
        color_column,
    ) = _validate_recommendation(
        dataframe,
        recommendation,
    )

    title = str(
        recommendation.get(
            "title",
            "Approved chart",
        )
    ).strip()

    # ---------------------------------------------------------
    # Correlation heatmap
    # ---------------------------------------------------------

    if chart_type == "heatmap":
        return _build_heatmap(
            dataframe,
            title,
        )

    # ---------------------------------------------------------
    # Histogram
    # ---------------------------------------------------------

    if chart_type == "histogram":
        x_column = _required_column(
            x_column,
            "x-axis column",
            chart_type,
        )

        selected_columns = [
            column
            for column in (
                x_column,
                color_column,
            )
            if column is not None
        ]

        plot_data = (
            dataframe[selected_columns]
            .dropna(subset=[x_column])
            .copy()
        )

        if plot_data.empty:
            raise ChartBuildError(
                f"'{x_column}' contains no usable values."
            )

        figure = px.histogram(
            plot_data,
            x=x_column,
            color=color_column,
            marginal="box",
            title=title,
        )

        transformation_note = (
            f"The distribution of '{x_column}' was plotted "
            "using record counts."
        )

    # ---------------------------------------------------------
    # Scatter plot
    # ---------------------------------------------------------

    elif chart_type == "scatter":
        x_column = _required_column(
            x_column,
            "x-axis column",
            chart_type,
        )

        y_column = _required_column(
            y_column,
            "y-axis column",
            chart_type,
        )

        selected_columns = list(
            dict.fromkeys(
                column
                for column in (
                    x_column,
                    y_column,
                    color_column,
                )
                if column is not None
            )
        )

        plot_data = dataframe[
            selected_columns
        ].copy()

        plot_data[x_column] = pd.to_numeric(
            plot_data[x_column],
            errors="coerce",
        )

        plot_data[y_column] = pd.to_numeric(
            plot_data[y_column],
            errors="coerce",
        )

        plot_data = plot_data.dropna(
            subset=[
                x_column,
                y_column,
            ]
        )

        if plot_data.empty:
            raise ChartBuildError(
                "The selected columns contain no usable "
                "numeric pairs."
            )

        figure = px.scatter(
            plot_data,
            x=x_column,
            y=y_column,
            color=color_column,
            hover_data=selected_columns,
            title=title,
        )

        transformation_note = (
            "Each point represents one record; incomplete "
            "axis pairs were excluded."
        )

    # ---------------------------------------------------------
    # Box plot
    # ---------------------------------------------------------

    elif chart_type == "box":
        y_column = _required_column(
            y_column,
            "y-axis column",
            chart_type,
        )

        selected_columns = list(
            dict.fromkeys(
                column
                for column in (
                    x_column,
                    y_column,
                    color_column,
                )
                if column is not None
            )
        )

        plot_data = dataframe[
            selected_columns
        ].copy()

        plot_data[y_column] = pd.to_numeric(
            plot_data[y_column],
            errors="coerce",
        )

        plot_data = plot_data.dropna(
            subset=[y_column]
        )

        if plot_data.empty:
            raise ChartBuildError(
                f"'{y_column}' contains no usable numeric values."
            )

        figure = px.box(
            plot_data,
            x=x_column,
            y=y_column,
            color=color_column,
            points="outliers",
            title=title,
        )

        transformation_note = (
            f"The distribution of '{y_column}' was compared "
            "using box plots."
        )

    # ---------------------------------------------------------
    # Bar, line, pie and funnel charts
    # ---------------------------------------------------------

    else:
        x_column = _required_column(
            x_column,
            "category/x-axis column",
            chart_type,
        )

        group_columns = [x_column]

        if (
            chart_type in {"bar", "line"}
            and color_column is not None
            and color_column != x_column
        ):
            group_columns.append(
                color_column
            )

        selected_columns = list(
            dict.fromkeys(
                column
                for column in (
                    *group_columns,
                    y_column,
                )
                if column is not None
            )
        )

        prepared_data = dataframe[
            selected_columns
        ].copy()

        prepared_data[x_column] = _parse_probable_dates(
            prepared_data[x_column]
        )

        (
            plot_data,
            value_column,
            transformation_note,
        ) = _aggregate_data(
            prepared_data,
            group_columns,
            y_column,
            aggregation,
        )

        if pd.api.types.is_datetime64_any_dtype(
            plot_data[x_column]
        ):
            plot_data = plot_data.sort_values(
                x_column
            )

        if chart_type == "bar":
            figure = px.bar(
                plot_data,
                x=x_column,
                y=value_column,
                color=color_column,
                title=title,
            )

        elif chart_type == "line":
            figure = px.line(
                plot_data,
                x=x_column,
                y=value_column,
                color=color_column,
                markers=True,
                title=title,
            )

        elif chart_type == "pie":
            figure = px.pie(
                plot_data,
                names=x_column,
                values=value_column,
                title=title,
            )

        else:
            plot_data = plot_data.sort_values(
                value_column,
                ascending=False,
            )

            figure = px.funnel(
                plot_data,
                y=x_column,
                x=value_column,
                title=title,
            )

    return ChartBuildResult(
        figure=_format_figure(
            figure,
            title,
        ),
        analysis_data=plot_data.head(
            MAX_ANALYSIS_ROWS
        ),
        transformation_note=transformation_note,
    )