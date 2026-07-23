"""
Machine-Learning Insight Service
================================

Generates a management-oriented interpretation of a completed ML model.

Only calculated results are sent to OpenAI:
- Test-set metrics
- Sample sizes
- Confusion matrix
- Selected predictions
- Feature influence
- Cluster profiles and quality metrics

The full uploaded CSV and trained model object are not sent.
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

from ml_engine import MLTrainingResult
from ml_insight_models import MLInsightReport


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_BUSINESS_CONTEXT_LENGTH = 4_000
MAX_TABLE_ROWS = 100


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class MLInsightServiceError(RuntimeError):
    """Raised when a usable ML interpretation cannot be obtained."""


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

ML_INSIGHT_SYSTEM_PROMPT = """
You are a senior marketing data scientist explaining a completed
machine-learning analysis to business managers.

Follow these rules carefully:

1. Use only the calculated results supplied in the request.
2. Do not invent metrics, benchmarks, variables or business facts.
3. Explain performance in simple business language.
4. Distinguish observed model findings from possible interpretations.
5. Feature importance or coefficients indicate association with predictions;
   they do not establish causation.
6. Test-set performance does not guarantee future production performance.
7. Mention small test samples, imbalance, leakage risk and instability where
   relevant.
8. For classification, explain the practical meaning of accuracy, precision,
   recall, F1 and ROC-AUC only when those metrics are supplied.
9. For regression, explain MAE, RMSE and R-squared only when supplied.
10. For clustering, explain silhouette and Davies-Bouldin scores cautiously.
11. Do not describe clustering as prediction.
12. Do not recommend operational deployment without further validation.
13. Prioritise marketing and commercial implications when supported.
14. Keep the narrative concise, specific and understandable to managers.
""".strip()


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def _clean_text(
    value: str,
    maximum_length: int,
) -> str:
    """Normalise whitespace and enforce a safe prompt-length limit."""

    cleaned_value = " ".join(value.split())
    return cleaned_value[:maximum_length]


def _serialise_dataframe(
    dataframe: pd.DataFrame | None,
) -> dict[str, Any] | None:
    """
    Convert a DataFrame into a compact JSON-compatible structure.

    Only the first rows are supplied to control token usage.
    """

    if dataframe is None or dataframe.empty:
        return None

    limited_data = dataframe.head(
        MAX_TABLE_ROWS
    ).copy()

    records = json.loads(
        limited_data.to_json(
            orient="records",
            date_format="iso",
        )
    )

    return {
        "total_rows": int(len(dataframe)),
        "rows_supplied": int(len(limited_data)),
        "columns": [
            str(column)
            for column in limited_data.columns
        ],
        "records": records,
    }


def _build_result_payload(
    *,
    training_result: MLTrainingResult,
    selected_recommendation: dict[str, Any],
    business_context: str,
) -> dict[str, Any]:
    """Create the structured analytical input sent to OpenAI."""

    cleaned_context = _clean_text(
        business_context,
        MAX_BUSINESS_CONTEXT_LENGTH,
    )

    return {
        "business_context": (
            cleaned_context
            or "No additional business context was provided."
        ),
        "selected_use_case": {
            "title": selected_recommendation.get(
                "title",
                "",
            ),
            "business_objective": selected_recommendation.get(
                "business_objective",
                "",
            ),
            "business_value": selected_recommendation.get(
                "business_value",
                "",
            ),
            "problem_type": training_result.problem_type,
            "model_name": training_result.model_name,
            "target_column": training_result.target_column,
            "feature_columns": training_result.feature_columns,
        },
        "calculated_results": {
            "metrics": training_result.metrics,
            "sample_summary": training_result.sample_summary,
            "warnings": training_result.warnings,
            "selected_cluster_count": (
                training_result.selected_cluster_count
            ),
            "confusion_matrix": _serialise_dataframe(
                training_result.confusion_matrix_table
            ),
            "test_predictions": _serialise_dataframe(
                training_result.predictions
            ),
            "feature_importance": _serialise_dataframe(
                training_result.feature_importance
            ),
            "cluster_profile": _serialise_dataframe(
                training_result.cluster_profile
            ),
            "cluster_count_evaluation": _serialise_dataframe(
                training_result.cluster_selection_scores
            ),
        },
    }


def _build_insight_request(
    *,
    training_result: MLTrainingResult,
    selected_recommendation: dict[str, Any],
    business_context: str,
) -> str:
    """Construct the user request sent to OpenAI."""

    payload = _build_result_payload(
        training_result=training_result,
        selected_recommendation=selected_recommendation,
        business_context=business_context,
    )

    return "\n".join(
        [
            "MACHINE-LEARNING ANALYTICAL INPUT",
            json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            "",
            "OUTPUT REQUIREMENT",
            (
                "Return a structured management-oriented interpretation "
                "using only the supplied calculated results."
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Public service
# ---------------------------------------------------------------------------

def generate_ml_insights(
    *,
    api_key: str,
    model: str,
    training_result: MLTrainingResult,
    selected_recommendation: dict[str, Any],
    business_context: str,
) -> MLInsightReport:
    """
    Ask OpenAI to interpret a completed ML workflow.

    Parameters
    ----------
    api_key:
        OpenAI API key loaded securely from configuration.

    model:
        Configured OpenAI model name.

    training_result:
        Calculated result returned by ``train_selected_model``.

    selected_recommendation:
        User-approved ML use case and configuration.

    business_context:
        User's description of the dataset and business objective.

    Returns
    -------
    MLInsightReport
        Validated management-oriented model interpretation.

    Raises
    ------
    MLInsightServiceError
        If configuration, communication or validation fails.
    """

    if not api_key.strip():
        raise MLInsightServiceError(
            "The OpenAI API key has not been configured."
        )

    if not model.strip():
        raise MLInsightServiceError(
            "The OpenAI model has not been configured."
        )

    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=2,
    )

    user_request = _build_insight_request(
        training_result=training_result,
        selected_recommendation=selected_recommendation,
        business_context=business_context,
    )

    try:
        response = client.responses.parse(
            model=model,
            input=[
                {
                    "role": "system",
                    "content": ML_INSIGHT_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_request,
                },
            ],
            text_format=MLInsightReport,
        )

        parsed_response = response.output_parsed

        if parsed_response is None:
            raise MLInsightServiceError(
                "OpenAI returned an interpretation that could not be parsed."
            )

        return parsed_response

    except RateLimitError as error:
        raise MLInsightServiceError(
            "The OpenAI API rate limit or usage limit was reached."
        ) from error

    except APIConnectionError as error:
        raise MLInsightServiceError(
            "The application could not connect to the OpenAI API."
        ) from error

    except APIStatusError as error:
        raise MLInsightServiceError(
            "OpenAI returned an API error "
            f"(status code {error.status_code})."
        ) from error

    except ValidationError as error:
        raise MLInsightServiceError(
            "The AI response did not match the required insight format."
        ) from error

    except MLInsightServiceError:
        raise

    except Exception as error:
        raise MLInsightServiceError(
            "An unexpected error occurred while interpreting "
            "the machine-learning results."
        ) from error