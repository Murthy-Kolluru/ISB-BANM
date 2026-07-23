"""
Machine-Learning Engine
=======================

Builds and evaluates the machine-learning recommendation selected by the user.

Supported workflows:
- Classification
- Regression
- K-Means clustering

Design principles:
- Python performs all preprocessing, training and numerical evaluation.
- Supervised models are evaluated on a held-out test set.
- Preprocessing is fitted only on training data through a scikit-learn Pipeline.
- Numeric and categorical features are processed separately.
- Identifier-like and unusable columns are excluded where necessary.
- Results are returned in structured objects for display and AI interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANDOM_STATE = 42
TEST_SIZE = 0.25

MIN_SUPERVISED_ROWS = 20
MIN_CLUSTERING_ROWS = 10

MAX_CLASSIFICATION_CLASSES = 20
MAX_CATEGORICAL_LEVELS = 50
MAX_FEATURE_IMPORTANCE_ROWS = 20

MIN_CLUSTERS = 2
MAX_CLUSTERS = 6


# ---------------------------------------------------------------------------
# Supported models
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


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class MLBuildError(ValueError):
    """Raised when the selected ML recommendation cannot be built safely."""


# ---------------------------------------------------------------------------
# Structured result
# ---------------------------------------------------------------------------

@dataclass
class MLTrainingResult:
    """Structured output from a completed machine-learning workflow."""

    problem_type: str
    model_name: str
    target_column: str | None
    feature_columns: list[str]

    metrics: dict[str, float]
    sample_summary: dict[str, int]

    predictions: pd.DataFrame | None = None
    confusion_matrix_table: pd.DataFrame | None = None
    feature_importance: pd.DataFrame | None = None

    cluster_profile: pd.DataFrame | None = None
    cluster_plot_data: pd.DataFrame | None = None
    cluster_selection_scores: pd.DataFrame | None = None

    selected_cluster_count: int | None = None
    trained_model: Any | None = None

    warnings: list[str] = field(
        default_factory=list
    )


# ---------------------------------------------------------------------------
# General validation
# ---------------------------------------------------------------------------

def _normalise_column_name(value: Any) -> str | None:
    """Return a clean column name or None."""

    if value is None:
        return None

    cleaned_value = str(value).strip()
    return cleaned_value or None


def _validate_recommendation(
    dataframe: pd.DataFrame,
    recommendation: Mapping[str, Any],
) -> tuple[
    str,
    str,
    str | None,
    list[str],
]:
    """
    Validate the selected recommendation against the uploaded dataset.

    Returns
    -------
    tuple
        Problem type, model name, target column and feature columns.
    """

    problem_type = str(
        recommendation.get(
            "problem_type",
            "",
        )
    ).strip().lower()

    model_name = str(
        recommendation.get(
            "recommended_model",
            "",
        )
    ).strip().lower()

    target_column = _normalise_column_name(
        recommendation.get(
            "target_column"
        )
    )

    feature_columns = [
        str(column).strip()
        for column in recommendation.get(
            "feature_columns",
            []
        )
        if str(column).strip()
    ]

    if problem_type not in {
        "classification",
        "regression",
        "clustering",
    }:
        raise MLBuildError(
            f"Unsupported problem type: {problem_type or 'missing'}."
        )

    if problem_type == "classification":
        if model_name not in CLASSIFICATION_MODELS:
            raise MLBuildError(
                f"'{model_name}' is not a supported classification model."
            )

    elif problem_type == "regression":
        if model_name not in REGRESSION_MODELS:
            raise MLBuildError(
                f"'{model_name}' is not a supported regression model."
            )

    else:
        if model_name not in CLUSTERING_MODELS:
            raise MLBuildError(
                f"'{model_name}' is not a supported clustering model."
            )

    if not feature_columns:
        raise MLBuildError(
            "At least one feature column is required."
        )

    if len(feature_columns) != len(
        set(feature_columns)
    ):
        raise MLBuildError(
            "The selected feature list contains duplicate columns."
        )

    referenced_columns = set(
        feature_columns
    )

    if target_column is not None:
        referenced_columns.add(
            target_column
        )

    missing_columns = sorted(
        referenced_columns.difference(
            dataframe.columns
        )
    )

    if missing_columns:
        raise MLBuildError(
            "The following selected columns are missing: "
            + ", ".join(missing_columns)
        )

    if problem_type in {
        "classification",
        "regression",
    }:
        if target_column is None:
            raise MLBuildError(
                "A target column is required for supervised modelling."
            )

        if target_column in feature_columns:
            raise MLBuildError(
                "The target column cannot also be used as a feature."
            )

    if (
        problem_type == "clustering"
        and target_column is not None
    ):
        raise MLBuildError(
            "Clustering must not have a target column."
        )

    return (
        problem_type,
        model_name,
        target_column,
        feature_columns,
    )


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

def _looks_like_datetime(
    column_name: str,
    series: pd.Series,
) -> bool:
    """Determine whether a feature probably contains dates."""

    if pd.api.types.is_datetime64_any_dtype(
        series
    ):
        return True

    if pd.api.types.is_numeric_dtype(
        series
    ):
        return False

    normalised_name = column_name.lower()

    date_terms = (
        "date",
        "time",
        "day",
        "month",
        "year",
    )

    name_suggests_date = any(
        term in normalised_name
        for term in date_terms
    )

    if not name_suggests_date:
        return False

    sample = (
        series.dropna()
        .astype(str)
        .head(100)
    )

    if sample.empty:
        return False

    parsed_sample = pd.to_datetime(
        sample,
        errors="coerce",
        format="mixed",
    )

    return bool(
        parsed_sample.notna().mean() >= 0.80
    )


def _expand_datetime_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Convert date columns into model-friendly calendar components.

    The original date column is replaced with:
    - Year
    - Month
    - Day
    - Day of week
    """

    prepared_data = dataframe.copy()
    transformation_notes: list[str] = []

    for column in list(
        prepared_data.columns
    ):
        series = prepared_data[column]

        if not _looks_like_datetime(
            str(column),
            series,
        ):
            continue

        parsed_dates = pd.to_datetime(
            series,
            errors="coerce",
            format="mixed",
        )

        prepared_data[
            f"{column}__year"
        ] = parsed_dates.dt.year

        prepared_data[
            f"{column}__month"
        ] = parsed_dates.dt.month

        prepared_data[
            f"{column}__day"
        ] = parsed_dates.dt.day

        prepared_data[
            f"{column}__dayofweek"
        ] = parsed_dates.dt.dayofweek

        prepared_data = prepared_data.drop(
            columns=[column]
        )

        transformation_notes.append(
            f"'{column}' was converted into calendar features."
        )

    return (
        prepared_data,
        transformation_notes,
    )


def _remove_unusable_features(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Remove empty and extremely high-cardinality categorical features.

    Free-form text and near-unique categorical fields can create thousands
    of dummy variables and are unsuitable for this classroom demonstration.
    """

    prepared_data = dataframe.copy()
    warnings: list[str] = []
    columns_to_remove: list[str] = []

    row_count = len(
        prepared_data
    )

    for column in prepared_data.columns:
        series = prepared_data[column]

        if series.isna().all():
            columns_to_remove.append(
                column
            )

            warnings.append(
                f"'{column}' was removed because all values are missing."
            )

            continue

        if (
            pd.api.types.is_object_dtype(series)
            or isinstance(
                series.dtype,
                pd.CategoricalDtype,
            )
        ):
            unique_count = series.nunique(
                dropna=True
            )

            uniqueness_ratio = (
                unique_count
                / max(
                    series.notna().sum(),
                    1,
                )
            )

            if (
                unique_count > MAX_CATEGORICAL_LEVELS
                or uniqueness_ratio > 0.80
            ):
                columns_to_remove.append(
                    column
                )

                warnings.append(
                    f"'{column}' was removed because it has "
                    "too many distinct categorical values."
                )

    if columns_to_remove:
        prepared_data = prepared_data.drop(
            columns=columns_to_remove
        )

    if prepared_data.shape[1] == 0:
        raise MLBuildError(
            "No usable model features remain after preprocessing."
        )

    return (
        prepared_data,
        warnings,
    )


def _prepare_feature_frame(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare selected features before train/test splitting."""

    selected_data = dataframe[
        feature_columns
    ].copy()

    (
        selected_data,
        date_notes,
    ) = _expand_datetime_features(
        selected_data
    )

    (
        selected_data,
        removal_warnings,
    ) = _remove_unusable_features(
        selected_data
    )

    return (
        selected_data,
        [
            *date_notes,
            *removal_warnings,
        ],
    )


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------

def _identify_feature_types(
    dataframe: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Separate numeric and categorical feature columns."""

    numeric_columns = [
        str(column)
        for column in dataframe.columns
        if (
            pd.api.types.is_numeric_dtype(
                dataframe[column]
            )
            and not pd.api.types.is_bool_dtype(
                dataframe[column]
            )
        )
    ]

    categorical_columns = [
        str(column)
        for column in dataframe.columns
        if column not in numeric_columns
    ]

    return (
        numeric_columns,
        categorical_columns,
    )


def _create_preprocessor(
    dataframe: pd.DataFrame,
) -> ColumnTransformer:
    """
    Create preprocessing for mixed numeric and categorical features.

    Numeric features:
    - Median imputation
    - Standard scaling

    Categorical features:
    - Most-frequent imputation
    - One-hot encoding
    """

    (
        numeric_columns,
        categorical_columns,
    ) = _identify_feature_types(
        dataframe
    )

    transformers: list[
        tuple[str, Pipeline, list[str]]
    ] = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent"
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    if not transformers:
        raise MLBuildError(
            "No numeric or categorical features were detected."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


# ---------------------------------------------------------------------------
# Estimator creation
# ---------------------------------------------------------------------------

def _create_estimator(
    model_name: str,
) -> Any:
    """Create the selected supported estimator."""

    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=2_000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )

    if model_name == "decision_tree_classifier":
        return DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )

    if model_name == "random_forest_classifier":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if model_name == "linear_regression":
        return LinearRegression()

    if model_name == "decision_tree_regressor":
        return DecisionTreeRegressor(
            max_depth=6,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
        )

    if model_name == "random_forest_regressor":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    raise MLBuildError(
        f"Unsupported model: {model_name}."
    )


# ---------------------------------------------------------------------------
# Train/test split
# ---------------------------------------------------------------------------

def _can_stratify(
    target: pd.Series,
) -> bool:
    """Check whether stratified splitting is feasible."""

    class_counts = target.value_counts(
        dropna=False
    )

    class_count = len(
        class_counts
    )

    estimated_test_rows = int(
        np.ceil(
            len(target) * TEST_SIZE
        )
    )

    return bool(
        class_count >= 2
        and class_counts.min() >= 2
        and estimated_test_rows >= class_count
    )


def _split_supervised_data(
    features: pd.DataFrame,
    target: pd.Series,
    problem_type: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Create a reproducible held-out test split."""

    stratify_target = None

    if (
        problem_type == "classification"
        and _can_stratify(target)
    ):
        stratify_target = target

    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=stratify_target,
    )


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def _extract_feature_importance(
    trained_pipeline: Pipeline,
) -> pd.DataFrame | None:
    """Extract model coefficients or feature importances."""

    preprocessor = trained_pipeline.named_steps[
        "preprocessor"
    ]

    estimator = trained_pipeline.named_steps[
        "model"
    ]

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        return None

    importance_values: np.ndarray | None = None

    if hasattr(
        estimator,
        "feature_importances_",
    ):
        importance_values = np.asarray(
            estimator.feature_importances_,
            dtype=float,
        )

    elif hasattr(
        estimator,
        "coef_",
    ):
        coefficients = np.asarray(
            estimator.coef_,
            dtype=float,
        )

        if coefficients.ndim == 1:
            importance_values = np.abs(
                coefficients
            )
        else:
            importance_values = np.mean(
                np.abs(coefficients),
                axis=0,
            )

    if importance_values is None:
        return None

    if len(feature_names) != len(
        importance_values
    ):
        return None

    importance_table = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": importance_values,
        }
    )

    importance_table["Feature"] = (
        importance_table["Feature"]
        .str.replace(
            "numeric__",
            "",
            regex=False,
        )
        .str.replace(
            "categorical__",
            "",
            regex=False,
        )
    )

    return (
        importance_table
        .sort_values(
            "Importance",
            ascending=False,
        )
        .head(
            MAX_FEATURE_IMPORTANCE_ROWS
        )
        .reset_index(
            drop=True
        )
    )


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _prepare_classification_target(
    dataframe: pd.DataFrame,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Remove missing targets and validate classification classes."""

    usable_rows = dataframe[
        target_column
    ].notna()

    filtered_data = dataframe.loc[
        usable_rows
    ].copy()

    target = filtered_data[
        target_column
    ].copy()

    class_count = target.nunique(
        dropna=True
    )

    if class_count < 2:
        raise MLBuildError(
            "Classification requires at least two target classes."
        )

    if class_count > MAX_CLASSIFICATION_CLASSES:
        raise MLBuildError(
            "The selected target has too many classes "
            "for this demonstration."
        )

    class_counts = target.value_counts()

    if class_counts.min() < 2:
        raise MLBuildError(
            "Each target class needs at least two observations."
        )

    return (
        filtered_data,
        target,
    )


def _calculate_classification_metrics(
    *,
    trained_pipeline: Pipeline,
    test_features: pd.DataFrame,
    test_target: pd.Series,
    predictions: np.ndarray,
) -> dict[str, float]:
    """Calculate classification metrics on the test set."""

    metrics = {
        "accuracy": round(
            float(
                accuracy_score(
                    test_target,
                    predictions,
                )
            ),
            4,
        ),
        "precision_weighted": round(
            float(
                precision_score(
                    test_target,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            4,
        ),
        "recall_weighted": round(
            float(
                recall_score(
                    test_target,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            4,
        ),
        "f1_weighted": round(
            float(
                f1_score(
                    test_target,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            4,
        ),
    }

    if not hasattr(
        trained_pipeline,
        "predict_proba",
    ):
        return metrics

    try:
        probabilities = trained_pipeline.predict_proba(
            test_features
        )

        classes = trained_pipeline.named_steps[
            "model"
        ].classes_

        if len(classes) == 2:
            metrics["roc_auc"] = round(
                float(
                    roc_auc_score(
                        test_target,
                        probabilities[:, 1],
                        labels=classes,
                    )
                ),
                4,
            )

        elif len(classes) > 2:
            metrics["roc_auc_weighted_ovr"] = round(
                float(
                    roc_auc_score(
                        test_target,
                        probabilities,
                        labels=classes,
                        average="weighted",
                        multi_class="ovr",
                    )
                ),
                4,
            )

    except ValueError:
        # ROC-AUC may be undefined when a test class is absent.
        pass

    return metrics


def _train_classification(
    *,
    dataframe: pd.DataFrame,
    model_name: str,
    target_column: str,
    feature_columns: list[str],
) -> MLTrainingResult:
    """Train and evaluate a classification model."""

    (
        filtered_data,
        target,
    ) = _prepare_classification_target(
        dataframe,
        target_column,
    )

    if len(filtered_data) < MIN_SUPERVISED_ROWS:
        raise MLBuildError(
            f"Classification requires at least "
            f"{MIN_SUPERVISED_ROWS} usable rows."
        )

    (
        features,
        warnings,
    ) = _prepare_feature_frame(
        filtered_data,
        feature_columns,
    )

    (
        train_features,
        test_features,
        train_target,
        test_target,
    ) = _split_supervised_data(
        features,
        target,
        "classification",
    )

    preprocessor = _create_preprocessor(
        train_features
    )

    estimator = _create_estimator(
        model_name
    )

    trained_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                estimator,
            ),
        ]
    )

    trained_pipeline.fit(
        train_features,
        train_target,
    )

    predictions = trained_pipeline.predict(
        test_features
    )

    metrics = _calculate_classification_metrics(
        trained_pipeline=trained_pipeline,
        test_features=test_features,
        test_target=test_target,
        predictions=predictions,
    )

    class_labels = list(
        trained_pipeline.named_steps[
            "model"
        ].classes_
    )

    confusion_table = pd.DataFrame(
        confusion_matrix(
            test_target,
            predictions,
            labels=class_labels,
        ),
        index=[
            f"Actual: {label}"
            for label in class_labels
        ],
        columns=[
            f"Predicted: {label}"
            for label in class_labels
        ],
    )

    prediction_table = pd.DataFrame(
        {
            "Actual": test_target.to_numpy(),
            "Predicted": predictions,
        }
    )

    if hasattr(
        trained_pipeline,
        "predict_proba",
    ):
        probabilities = trained_pipeline.predict_proba(
            test_features
        )

        if probabilities.shape[1] == 2:
            prediction_table[
                f"Probability: {class_labels[1]}"
            ] = probabilities[:, 1]

    feature_importance = _extract_feature_importance(
        trained_pipeline
    )

    return MLTrainingResult(
        problem_type="classification",
        model_name=model_name,
        target_column=target_column,
        feature_columns=feature_columns,
        metrics=metrics,
        sample_summary={
            "total_usable_rows": int(
                len(filtered_data)
            ),
            "training_rows": int(
                len(train_features)
            ),
            "test_rows": int(
                len(test_features)
            ),
            "feature_count_before_encoding": int(
                features.shape[1]
            ),
            "class_count": int(
                target.nunique()
            ),
        },
        predictions=prediction_table,
        confusion_matrix_table=confusion_table,
        feature_importance=feature_importance,
        trained_model=trained_pipeline,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def _prepare_regression_target(
    dataframe: pd.DataFrame,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Convert the regression target to numeric and remove unusable rows."""

    numeric_target = pd.to_numeric(
        dataframe[target_column],
        errors="coerce",
    )

    usable_rows = numeric_target.notna()

    filtered_data = dataframe.loc[
        usable_rows
    ].copy()

    target = numeric_target.loc[
        usable_rows
    ]

    if target.nunique() < 3:
        raise MLBuildError(
            "Regression requires at least three distinct target values."
        )

    return (
        filtered_data,
        target,
    )


def _train_regression(
    *,
    dataframe: pd.DataFrame,
    model_name: str,
    target_column: str,
    feature_columns: list[str],
) -> MLTrainingResult:
    """Train and evaluate a regression model."""

    (
        filtered_data,
        target,
    ) = _prepare_regression_target(
        dataframe,
        target_column,
    )

    if len(filtered_data) < MIN_SUPERVISED_ROWS:
        raise MLBuildError(
            f"Regression requires at least "
            f"{MIN_SUPERVISED_ROWS} usable rows."
        )

    (
        features,
        warnings,
    ) = _prepare_feature_frame(
        filtered_data,
        feature_columns,
    )

    (
        train_features,
        test_features,
        train_target,
        test_target,
    ) = _split_supervised_data(
        features,
        target,
        "regression",
    )

    preprocessor = _create_preprocessor(
        train_features
    )

    estimator = _create_estimator(
        model_name
    )

    trained_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                estimator,
            ),
        ]
    )

    trained_pipeline.fit(
        train_features,
        train_target,
    )

    predictions = trained_pipeline.predict(
        test_features
    )

    rmse = np.sqrt(
        mean_squared_error(
            test_target,
            predictions,
        )
    )

    metrics = {
        "mae": round(
            float(
                mean_absolute_error(
                    test_target,
                    predictions,
                )
            ),
            4,
        ),
        "rmse": round(
            float(rmse),
            4,
        ),
        "r2": round(
            float(
                r2_score(
                    test_target,
                    predictions,
                )
            ),
            4,
        ),
    }

    prediction_table = pd.DataFrame(
        {
            "Actual": test_target.to_numpy(),
            "Predicted": predictions,
        }
    )

    prediction_table["Residual"] = (
        prediction_table["Actual"]
        - prediction_table["Predicted"]
    )

    feature_importance = _extract_feature_importance(
        trained_pipeline
    )

    return MLTrainingResult(
        problem_type="regression",
        model_name=model_name,
        target_column=target_column,
        feature_columns=feature_columns,
        metrics=metrics,
        sample_summary={
            "total_usable_rows": int(
                len(filtered_data)
            ),
            "training_rows": int(
                len(train_features)
            ),
            "test_rows": int(
                len(test_features)
            ),
            "feature_count_before_encoding": int(
                features.shape[1]
            ),
        },
        predictions=prediction_table,
        feature_importance=feature_importance,
        trained_model=trained_pipeline,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def _select_cluster_count(
    transformed_features: np.ndarray,
) -> tuple[
    int,
    pd.DataFrame,
]:
    """
    Select the cluster count with the highest silhouette score.

    Candidate values range from 2 to 6, subject to sample size.
    """

    row_count = transformed_features.shape[0]

    maximum_candidate = min(
        MAX_CLUSTERS,
        row_count - 1,
    )

    if maximum_candidate < MIN_CLUSTERS:
        raise MLBuildError(
            "There are too few rows to form multiple clusters."
        )

    score_rows: list[
        dict[str, float | int]
    ] = []

    for cluster_count in range(
        MIN_CLUSTERS,
        maximum_candidate + 1,
    ):
        model = KMeans(
            n_clusters=cluster_count,
            random_state=RANDOM_STATE,
            n_init=10,
        )

        labels = model.fit_predict(
            transformed_features
        )

        unique_labels = np.unique(
            labels
        )

        if len(unique_labels) < 2:
            continue

        silhouette = silhouette_score(
            transformed_features,
            labels,
        )

        davies_bouldin = davies_bouldin_score(
            transformed_features,
            labels,
        )

        score_rows.append(
            {
                "Clusters": cluster_count,
                "Silhouette_Score": round(
                    float(silhouette),
                    4,
                ),
                "Davies_Bouldin_Index": round(
                    float(davies_bouldin),
                    4,
                ),
            }
        )

    if not score_rows:
        raise MLBuildError(
            "A valid clustering solution could not be found."
        )

    score_table = pd.DataFrame(
        score_rows
    )

    best_row = score_table.sort_values(
        [
            "Silhouette_Score",
            "Davies_Bouldin_Index",
        ],
        ascending=[
            False,
            True,
        ],
    ).iloc[0]

    return (
        int(best_row["Clusters"]),
        score_table,
    )


def _create_cluster_profile(
    original_features: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Create a business-readable summary of each cluster."""

    profile_data = original_features.copy()

    profile_data["Cluster"] = labels

    profile_rows: list[
        dict[str, Any]
    ] = []

    for cluster_number, cluster_data in profile_data.groupby(
        "Cluster"
    ):
        profile_row: dict[str, Any] = {
            "Cluster": int(
                cluster_number
            ),
            "Customers_or_Records": int(
                len(cluster_data)
            ),
            "Share_Percent": round(
                len(cluster_data)
                / len(profile_data)
                * 100,
                2,
            ),
        }

        for column in original_features.columns:
            series = cluster_data[column]

            if pd.api.types.is_numeric_dtype(
                series
            ):
                profile_row[
                    f"Average_{column}"
                ] = round(
                    float(
                        pd.to_numeric(
                            series,
                            errors="coerce",
                        ).mean()
                    ),
                    2,
                )

            else:
                non_missing_values = (
                    series.dropna()
                    .astype(str)
                )

                if not non_missing_values.empty:
                    profile_row[
                        f"Most_Common_{column}"
                    ] = (
                        non_missing_values
                        .value_counts()
                        .index[0]
                    )

        profile_rows.append(
            profile_row
        )

    return pd.DataFrame(
        profile_rows
    ).sort_values(
        "Cluster"
    ).reset_index(
        drop=True
    )


def _create_cluster_plot_data(
    transformed_features: np.ndarray,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Create two-dimensional PCA coordinates for cluster visualisation."""

    if transformed_features.shape[1] >= 2:
        coordinates = PCA(
            n_components=2,
            random_state=RANDOM_STATE,
        ).fit_transform(
            transformed_features
        )

    else:
        coordinates = np.column_stack(
            [
                transformed_features[:, 0],
                np.zeros(
                    transformed_features.shape[0]
                ),
            ]
        )

    return pd.DataFrame(
        {
            "Component_1": coordinates[:, 0],
            "Component_2": coordinates[:, 1],
            "Cluster": labels.astype(str),
        }
    )


def _train_clustering(
    *,
    dataframe: pd.DataFrame,
    model_name: str,
    feature_columns: list[str],
) -> MLTrainingResult:
    """Build and evaluate a K-Means clustering model."""

    if len(dataframe) < MIN_CLUSTERING_ROWS:
        raise MLBuildError(
            f"Clustering requires at least "
            f"{MIN_CLUSTERING_ROWS} rows."
        )

    (
        prepared_features,
        warnings,
    ) = _prepare_feature_frame(
        dataframe,
        feature_columns,
    )

    preprocessor = _create_preprocessor(
        prepared_features
    )

    transformed_features = preprocessor.fit_transform(
        prepared_features
    )

    if not np.isfinite(
        transformed_features
    ).all():
        raise MLBuildError(
            "The transformed clustering features contain invalid values."
        )

    (
        selected_cluster_count,
        cluster_selection_scores,
    ) = _select_cluster_count(
        transformed_features
    )

    clustering_model = KMeans(
        n_clusters=selected_cluster_count,
        random_state=RANDOM_STATE,
        n_init=10,
    )

    labels = clustering_model.fit_predict(
        transformed_features
    )

    metrics = {
        "silhouette": round(
            float(
                silhouette_score(
                    transformed_features,
                    labels,
                )
            ),
            4,
        ),
        "davies_bouldin": round(
            float(
                davies_bouldin_score(
                    transformed_features,
                    labels,
                )
            ),
            4,
        ),
        "inertia": round(
            float(
                clustering_model.inertia_
            ),
            4,
        ),
    }

    cluster_profile = _create_cluster_profile(
        dataframe[
            feature_columns
        ].copy(),
        labels,
    )

    cluster_plot_data = _create_cluster_plot_data(
        transformed_features,
        labels,
    )

    trained_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor,
            ),
            (
                "model",
                clustering_model,
            ),
        ]
    )

    return MLTrainingResult(
        problem_type="clustering",
        model_name=model_name,
        target_column=None,
        feature_columns=feature_columns,
        metrics=metrics,
        sample_summary={
            "total_usable_rows": int(
                len(prepared_features)
            ),
            "feature_count_before_encoding": int(
                prepared_features.shape[1]
            ),
            "selected_clusters": int(
                selected_cluster_count
            ),
        },
        cluster_profile=cluster_profile,
        cluster_plot_data=cluster_plot_data,
        cluster_selection_scores=cluster_selection_scores,
        selected_cluster_count=selected_cluster_count,
        trained_model=trained_pipeline,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def train_selected_model(
    *,
    dataframe: pd.DataFrame,
    recommendation: Mapping[str, Any],
) -> MLTrainingResult:
    """
    Build and evaluate the user-approved machine-learning recommendation.

    Parameters
    ----------
    dataframe:
        Uploaded CSV represented as a pandas DataFrame.

    recommendation:
        Selected structured recommendation produced by OpenAI.

    Returns
    -------
    MLTrainingResult
        Model metrics, predictions, importance and diagnostic outputs.

    Raises
    ------
    MLBuildError
        If the recommendation or dataset cannot support the model.
    """

    if dataframe.empty:
        raise MLBuildError(
            "Cannot build a model from an empty dataset."
        )

    (
        problem_type,
        model_name,
        target_column,
        feature_columns,
    ) = _validate_recommendation(
        dataframe,
        recommendation,
    )

    if problem_type == "classification":
        return _train_classification(
            dataframe=dataframe,
            model_name=model_name,
            target_column=str(
                target_column
            ),
            feature_columns=feature_columns,
        )

    if problem_type == "regression":
        return _train_regression(
            dataframe=dataframe,
            model_name=model_name,
            target_column=str(
                target_column
            ),
            feature_columns=feature_columns,
        )

    return _train_clustering(
        dataframe=dataframe,
        model_name=model_name,
        feature_columns=feature_columns,
    )