"""
Machine-Learning Insight User Interface
=======================================

Displays the structured AI interpretation of a completed
machine-learning workflow.

Presentation is kept separate from model training and API logic so that
each part of the application remains easier to maintain.
"""

from __future__ import annotations

from collections.abc import Iterable

import streamlit as st

from ml_insight_models import MLInsightReport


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

    st.markdown(f"### {heading}")

    for item in cleaned_items:
        st.markdown(f"- {item}")


def display_ml_insight_report(
    report: MLInsightReport,
) -> None:
    """
    Display the complete management-oriented model interpretation.

    Parameters
    ----------
    report:
        Validated insight report returned by OpenAI.
    """

    st.divider()
    st.markdown("## AI Model Narrative")

    st.markdown("### Executive Summary")
    st.write(report.executive_summary)

    st.markdown("### Performance Assessment")
    st.write(report.performance_assessment)

    _display_items(
        "What the Model Results Show",
        report.model_findings,
    )

    _display_items(
        "Possible Interpretations",
        report.possible_interpretations,
    )

    _display_items(
        "Marketing Implications",
        report.marketing_implications,
    )

    if report.limitations:
        with st.expander(
            "Important Limitations",
            expanded=True,
        ):
            for limitation in report.limitations:
                st.warning(limitation)

    _display_items(
        "Recommended Next Actions",
        report.recommended_actions,
    )