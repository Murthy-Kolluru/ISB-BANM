"""
Chart Insight User Interface
============================

Renders the structured AI analysis of generated charts.

Keeping presentation logic outside ``app.py`` makes the main Streamlit
application easier to maintain and test.
"""

from __future__ import annotations

from typing import Iterable

import streamlit as st

from ai_models import ChartInsightReport, IndividualChartInsight


def _display_items(
    heading: str,
    items: Iterable[str],
) -> None:
    """Display a heading followed by concise bullet points."""

    cleaned_items = [
        str(item).strip()
        for item in items
        if str(item).strip()
    ]

    if not cleaned_items:
        return

    st.markdown(f"**{heading}**")

    for item in cleaned_items:
        st.markdown(f"- {item}")


def _display_chart_insight(
    insight: IndividualChartInsight,
    chart_number: int,
) -> None:
    """Display the narrative for one generated chart."""

    with st.container(border=True):
        st.markdown(
            f"### {chart_number}. {insight.chart_title}"
        )

        _display_items(
            "What the calculated data shows",
            insight.observed_patterns,
        )

        _display_items(
            "Possible interpretations",
            insight.possible_interpretations,
        )

        _display_items(
            "Marketing implications",
            insight.marketing_implications,
        )

        _display_items(
            "Questions for further investigation",
            insight.follow_up_questions,
        )


def display_chart_insight_report(
    report: ChartInsightReport,
) -> None:
    """
    Display the complete chart insight report.

    Parameters
    ----------
    report:
        Validated structured response returned by OpenAI.
    """

    st.divider()
    st.markdown("## AI Narrative and Insights")

    st.markdown("### Executive Summary")
    st.write(report.executive_summary)

    st.markdown("## Chart-by-Chart Analysis")

    for chart_number, insight in enumerate(
        report.chart_insights,
        start=1,
    ):
        _display_chart_insight(
            insight=insight,
            chart_number=chart_number,
        )

    if report.recommended_actions:
        st.markdown("## Recommended Actions")

        for action in report.recommended_actions:
            st.markdown(f"- {action}")

    if report.overall_cautions:
        with st.expander(
            "Overall analytical cautions",
            expanded=True,
        ):
            for caution in report.overall_cautions:
                st.warning(caution)