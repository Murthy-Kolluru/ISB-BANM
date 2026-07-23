"""
Machine-Learning Insight Models
===============================

Defines the validated structure used for the AI-generated interpretation
of completed machine-learning results.

The narrative must:
- Use only the calculated model results supplied by Python.
- Explain performance in business language.
- Separate observed findings from possible interpretations.
- Avoid causal claims.
- Highlight limitations before recommending action.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class MLInsightReport(BaseModel):
    """Management-oriented interpretation of a trained ML model."""

    executive_summary: str = Field(
        description=(
            "Concise summary of what the model attempted, "
            "how well it performed and whether it appears useful."
        )
    )

    performance_assessment: str = Field(
        description=(
            "Clear explanation of the reported evaluation metrics "
            "using business-friendly language."
        )
    )

    model_findings: list[str] = Field(
        min_length=1,
        max_length=6,
        description=(
            "Important findings directly supported by model metrics, "
            "predictions, feature influence or cluster profiles."
        ),
    )

    possible_interpretations: list[str] = Field(
        max_length=5,
        description=(
            "Plausible explanations presented cautiously. "
            "Return an empty list when interpretation would be speculative."
        ),
    )

    marketing_implications: list[str] = Field(
        max_length=5,
        description=(
            "Potential marketing or commercial uses of the model."
        ),
    )

    limitations: list[str] = Field(
        min_length=1,
        max_length=6,
        description=(
            "Important limitations involving sample size, data quality, "
            "generalisation, leakage, imbalance or causal interpretation."
        ),
    )

    recommended_actions: list[str] = Field(
        max_length=5,
        description=(
            "Practical next analytical or business actions."
        ),
    )