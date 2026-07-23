"""
Machine-Learning Recommendation Service
=======================================

Connects the application to OpenAI for machine-learning recommendations.

The complete CSV is not sent to OpenAI. The service uses:
- Dataset profile and summary statistics.
- Column names and detected semantic types.
- Representative values.
- User-provided business context.

The returned recommendations are validated against the uploaded dataset.
"""

from __future__ import annotations

import json
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError

from ml_models import MLRecommendationSet


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_BUSINESS_CONTEXT_LENGTH = 4_000
MAX_ADDITIONAL_REQUEST_LENGTH = 2_000


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class MLServiceError(RuntimeError):
    """Raised when valid ML recommendations cannot be obtained."""


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

ML_RECOMMENDATION_SYSTEM_PROMPT = """
You are an experienced marketing data scientist.

Recommend feasible machine-learning problems for an uploaded CSV dataset.

Follow these rules carefully:

1. Recommend between two and four feasible ML use cases.
2. Prioritise marketing and commercial decisions when supported by the data.
3. Use only exact column names supplied in the dataset profile.
4. Never invent columns or calculated features.
5. Recommend only classification, regression or clustering.
6. Recommend only the supported models listed below.
7. Do not use identifier columns as predictive features.
8. Exclude columns that would create target leakage.
9. For classification, choose a categorical or binary target.
10. For regression, choose a meaningful numeric target.
11. For clustering, use only appropriate customer or behavioural features.
12. Avoid targets with excessive missing values.
13. Consider whether the number of rows is adequate.
14. Mention class imbalance, leakage, small samples and data-quality risks.
15. Keep explanations concise and understandable to business managers.

Supported classification models:
- logistic_regression
- decision_tree_classifier
- random_forest_classifier

Supported regression models:
- linear_regression
- decision_tree_regressor
- random_forest_regressor

Supported clustering models:
- kmeans

Supported classification metrics:
- accuracy
- precision
- recall
- f1
- roc_auc

Supported regression metrics:
- mae
- rmse
- r2

Supported clustering metrics:
- silhouette
- davies_bouldin
""".strip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_text(
    value: str,
    maximum_length: int,
) -> str:
    """Normalise whitespace and enforce a prompt-length limit."""

    cleaned_value = " ".join(value.split())
    return cleaned_value[:maximum_length]


def _build_ml_request(
    *,
    dataset_profile: dict[str, Any],
    business_context: str,
    additional_request: str | None,
) -> str:
    """Construct the user request sent to OpenAI."""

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
            "No business description was provided. Infer possible "
            "machine-learning use cases cautiously from the dataset."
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
                    "Use this request to guide the recommendations while "
                    "obeying all dataset, model and column constraints."
                ),
            ]
        )

    request_sections.extend(
        [
            "",
            "OUTPUT REQUIREMENT",
            (
                "Return a structured set of feasible machine-learning "
                "recommendations using exact CSV column names."
            ),
        ]
    )

    return "\n".join(request_sections)


def _validate_column_references(
    recommendation_set: MLRecommendationSet,
    dataset_profile: dict[str, Any],
) -> None:
    """Ensure all recommended targets and features exist in the CSV."""

    valid_columns = {
        str(column["name"])
        for column in dataset_profile.get("columns", [])
    }

    if not valid_columns:
        raise MLServiceError(
            "The dataset profile does not contain usable columns."
        )

    invalid_references: list[str] = []

    for recommendation in recommendation_set.recommendations:
        if (
            recommendation.target_column is not None
            and recommendation.target_column not in valid_columns
        ):
            invalid_references.append(
                (
                    f"Recommendation {recommendation.recommendation_id}: "
                    f"unknown target column "
                    f"'{recommendation.target_column}'."
                )
            )

        for feature_column in recommendation.feature_columns:
            if feature_column not in valid_columns:
                invalid_references.append(
                    (
                        f"Recommendation "
                        f"{recommendation.recommendation_id}: "
                        f"unknown feature column '{feature_column}'."
                    )
                )

    if invalid_references:
        raise MLServiceError(
            "The AI returned invalid column references. "
            + " ".join(invalid_references)
        )


def _validate_feature_lists(
    recommendation_set: MLRecommendationSet,
) -> None:
    """Check for duplicate features and identifier-like columns."""

    validation_errors: list[str] = []

    for recommendation in recommendation_set.recommendations:
        feature_columns = recommendation.feature_columns

        if len(feature_columns) != len(set(feature_columns)):
            validation_errors.append(
                (
                    f"Recommendation {recommendation.recommendation_id} "
                    "contains duplicate feature columns."
                )
            )

        identifier_features = [
            column
            for column in feature_columns
            if (
                str(column).strip().lower() == "id"
                or str(column).strip().lower().endswith("_id")
                or "identifier" in str(column).strip().lower()
            )
        ]

        if identifier_features:
            validation_errors.append(
                (
                    f"Recommendation {recommendation.recommendation_id} "
                    "uses identifier-like feature(s): "
                    + ", ".join(identifier_features)
                    + "."
                )
            )

    if validation_errors:
        raise MLServiceError(
            "The AI returned unsuitable feature selections. "
            + " ".join(validation_errors)
        )


# ---------------------------------------------------------------------------
# Public service
# ---------------------------------------------------------------------------

def generate_ml_recommendations(
    *,
    api_key: str,
    model: str,
    dataset_profile: dict[str, Any],
    business_context: str,
    additional_request: str | None = None,
) -> MLRecommendationSet:
    """
    Ask OpenAI to recommend feasible ML problems.

    Parameters
    ----------
    api_key:
        OpenAI API key loaded securely from configuration.

    model:
        Configured OpenAI model name.

    dataset_profile:
        Structured profile created by ``profile_dataframe``.

    business_context:
        User's description of the dataset and business objective.

    additional_request:
        Optional instruction such as:
        "Suggest a customer segmentation model."

    Returns
    -------
    MLRecommendationSet
        Validated machine-learning recommendations.

    Raises
    ------
    MLServiceError
        If configuration, communication or validation fails.
    """

    if not api_key.strip():
        raise MLServiceError(
            "The OpenAI API key has not been configured."
        )

    if not model.strip():
        raise MLServiceError(
            "The OpenAI model has not been configured."
        )

    if not dataset_profile.get("columns"):
        raise MLServiceError(
            "The dataset profile contains no columns."
        )

    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
        max_retries=2,
    )

    user_request = _build_ml_request(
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
                    "content": ML_RECOMMENDATION_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_request,
                },
            ],
            text_format=MLRecommendationSet,
        )

        parsed_response = response.output_parsed

        if parsed_response is None:
            raise MLServiceError(
                "OpenAI returned recommendations that could not be parsed."
            )

        _validate_column_references(
            recommendation_set=parsed_response,
            dataset_profile=dataset_profile,
        )

        _validate_feature_lists(
            recommendation_set=parsed_response,
        )

        return parsed_response

    except RateLimitError as error:
        raise MLServiceError(
            "The OpenAI API rate limit or usage limit was reached."
        ) from error

    except APIConnectionError as error:
        raise MLServiceError(
            "The application could not connect to the OpenAI API."
        ) from error

    except APIStatusError as error:
        raise MLServiceError(
            "OpenAI returned an API error "
            f"(status code {error.status_code})."
        ) from error

    except ValidationError as error:
        raise MLServiceError(
            "The AI response did not match the required ML format."
        ) from error

    except MLServiceError:
        raise

    except Exception as error:
        raise MLServiceError(
            "An unexpected error occurred while generating "
            "machine-learning recommendations."
        ) from error