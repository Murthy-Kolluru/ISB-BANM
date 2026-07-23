"""
Structured Machine-Learning Response Models
===========================================

Defines validated structures for AI-generated machine-learning
recommendations.

The schemas ensure that:
- Only supported problem types and models are recommended.
- Classification and regression recommendations include a target.
- Clustering recommendations do not include a target.
- Feature names can later be validated against the uploaded CSV.
- Model recommendations remain understandable to business users.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Supported machine-learning options
# ---------------------------------------------------------------------------

ProblemType = Literal[
    "classification",
    "regression",
    "clustering",
]

ModelType = Literal[
    # Classification
    "logistic_regression",
    "decision_tree_classifier",
    "random_forest_classifier",

    # Regression
    "linear_regression",
    "decision_tree_regressor",
    "random_forest_regressor",

    # Clustering
    "kmeans",
]

MetricType = Literal[
    # Classification
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",

    # Regression
    "mae",
    "rmse",
    "r2",

    # Clustering
    "silhouette",
    "davies_bouldin",
]


# ---------------------------------------------------------------------------
# Compatibility rules
# ---------------------------------------------------------------------------

CLASSIFICATION_MODELS = {
    "logistic_regression",
    "decision_tree_classifier",
    "random_forest_classifier",
}

REGRESSION_MODELS = {
    "linear_regression",
    "decision_tree_regressor",
    "random_forest_regressor",
}

CLUSTERING_MODELS = {
    "kmeans",
}

CLASSIFICATION_METRICS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
}

REGRESSION_METRICS = {
    "mae",
    "rmse",
    "r2",
}

CLUSTERING_METRICS = {
    "silhouette",
    "davies_bouldin",
}


# ---------------------------------------------------------------------------
# Recommendation models
# ---------------------------------------------------------------------------

class MLRecommendation(BaseModel):
    """One machine-learning problem proposed by the AI agent."""

    recommendation_id: int = Field(
        description="Sequential recommendation number beginning with 1."
    )

    title: str = Field(
        description=(
            "Short, business-friendly title for the machine-learning use case."
        )
    )

    business_objective: str = Field(
        description=(
            "The marketing or commercial decision the model could support."
        )
    )

    problem_type: ProblemType = Field(
        description=(
            "The type of machine-learning problem: "
            "classification, regression or clustering."
        )
    )

    target_column: str | None = Field(
        description=(
            "Exact CSV target column for classification or regression. "
            "Use null for clustering."
        )
    )

    feature_columns: list[str] = Field(
        min_length=1,
        description=(
            "Exact CSV columns proposed as model inputs. "
            "Do not include the target column."
        ),
    )

    recommended_model: ModelType = Field(
        description="The preferred supported model."
    )

    alternative_models: list[ModelType] = Field(
        max_length=2,
        description=(
            "Up to two supported alternative models. "
            "Return an empty list when no alternative is needed."
        ),
    )

    evaluation_metrics: list[MetricType] = Field(
        min_length=1,
        max_length=5,
        description=(
            "Metrics appropriate for the proposed problem type."
        ),
    )

    rationale: str = Field(
        description=(
            "Why the proposed model and features are suitable."
        )
    )

    business_value: str = Field(
        description=(
            "How the model could potentially be used in marketing "
            "or commercial decision-making."
        )
    )

    risks_and_cautions: list[str] = Field(
        max_length=5,
        description=(
            "Potential leakage, data-quality, imbalance, sample-size "
            "or interpretation concerns."
        ),
    )

    @model_validator(mode="after")
    def validate_recommendation(self) -> "MLRecommendation":
        """Validate target, model and metric compatibility."""

        selected_models = {
            self.recommended_model,
            *self.alternative_models,
        }

        selected_metrics = set(
            self.evaluation_metrics
        )

        if self.problem_type == "classification":
            if not self.target_column:
                raise ValueError(
                    "Classification requires a target column."
                )

            if not selected_models.issubset(
                CLASSIFICATION_MODELS
            ):
                raise ValueError(
                    "Classification recommendations contain "
                    "an incompatible model."
                )

            if not selected_metrics.issubset(
                CLASSIFICATION_METRICS
            ):
                raise ValueError(
                    "Classification recommendations contain "
                    "an incompatible metric."
                )

        elif self.problem_type == "regression":
            if not self.target_column:
                raise ValueError(
                    "Regression requires a target column."
                )

            if not selected_models.issubset(
                REGRESSION_MODELS
            ):
                raise ValueError(
                    "Regression recommendations contain "
                    "an incompatible model."
                )

            if not selected_metrics.issubset(
                REGRESSION_METRICS
            ):
                raise ValueError(
                    "Regression recommendations contain "
                    "an incompatible metric."
                )

        elif self.problem_type == "clustering":
            if self.target_column is not None:
                raise ValueError(
                    "Clustering must not include a target column."
                )

            if not selected_models.issubset(
                CLUSTERING_MODELS
            ):
                raise ValueError(
                    "Clustering recommendations contain "
                    "an incompatible model."
                )

            if not selected_metrics.issubset(
                CLUSTERING_METRICS
            ):
                raise ValueError(
                    "Clustering recommendations contain "
                    "an incompatible metric."
                )

        if (
            self.target_column
            and self.target_column in self.feature_columns
        ):
            raise ValueError(
                "The target column must not also appear "
                "in the feature columns."
            )

        return self


class MLRecommendationSet(BaseModel):
    """Complete AI response containing several ML recommendations."""

    dataset_observation: str = Field(
        description=(
            "Brief assessment of the dataset's machine-learning potential."
        )
    )

    recommendations: list[MLRecommendation] = Field(
        min_length=2,
        max_length=4,
        description=(
            "Between two and four feasible machine-learning recommendations."
        ),
    )

    cautions: list[str] = Field(
        description=(
            "Dataset-level limitations or modelling cautions. "
            "Return an empty list when none are material."
        )
    )