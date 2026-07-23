"""
Dataset Profiling Utilities
===========================

This module examines a pandas DataFrame and creates a compact profile suitable
for:

1. Displaying data-quality information to the user.
2. Supplying structured context to the OpenAI model.
3. Identifying numeric, categorical, date, text and identifier columns.

The profiling process does not alter the original dataset.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_string_dtype,
)


# ---------------------------------------------------------------------------
# Profiling configuration
# ---------------------------------------------------------------------------

MAX_SAMPLE_VALUES = 5
DATE_DETECTION_SAMPLE_SIZE = 100
DATE_PARSE_THRESHOLD = 0.80
IDENTIFIER_UNIQUENESS_THRESHOLD = 0.95
TEXT_AVERAGE_LENGTH_THRESHOLD = 40


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _make_json_safe(value: Any) -> Any:
    """
    Convert pandas and NumPy values into JSON-compatible Python values.

    OpenAI requests will eventually contain this profile as JSON. Values such
    as pandas timestamps and NumPy numeric types therefore need conversion.
    """

    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass

    return str(value) if not isinstance(value, (str, int, float, bool)) else value


def _get_sample_values(series: pd.Series) -> list[Any]:
    """Return a small set of representative non-null values."""

    unique_values = series.dropna().unique()[:MAX_SAMPLE_VALUES]
    return [_make_json_safe(value) for value in unique_values]


def _looks_like_identifier(column_name: str, series: pd.Series) -> bool:
    """
    Determine whether a column is probably an identifier.

    High uniqueness alone is not enough because measures such as transaction
    amounts may also be unique. The column name must also resemble a common
    identifier name.
    """

    if series.dropna().empty:
        return False

    normalised_name = column_name.strip().lower().replace(" ", "_")

    identifier_terms = (
        "id",
        "_id",
        "id_",
        "identifier",
        "customer_number",
        "account_number",
        "invoice_number",
        "order_number",
        "transaction_number",
        "record_number",
        "key",
    )

    name_suggests_identifier = (
        normalised_name == "id"
        or any(term in normalised_name for term in identifier_terms)
    )

    uniqueness_ratio = series.nunique(dropna=True) / max(series.notna().sum(), 1)

    return (
        name_suggests_identifier
        and uniqueness_ratio >= IDENTIFIER_UNIQUENESS_THRESHOLD
    )


def _looks_like_date(series: pd.Series) -> bool:
    """
    Determine whether a text column probably contains dates.

    Only a sample is parsed to avoid unnecessary processing on large files.
    Numeric columns are excluded because integers can be incorrectly
    interpreted as timestamps.
    """

    if is_datetime64_any_dtype(series):
        return True

    if is_numeric_dtype(series) or is_bool_dtype(series):
        return False

    sample = series.dropna().astype(str).head(DATE_DETECTION_SAMPLE_SIZE)

    if sample.empty:
        return False

    parsed_sample = pd.to_datetime(sample, errors="coerce")
    parse_success_rate = parsed_sample.notna().mean()

    return bool(parse_success_rate >= DATE_PARSE_THRESHOLD)


def _looks_like_boolean(series: pd.Series) -> bool:
    """Identify native or text-based binary variables."""

    if is_bool_dtype(series):
        return True

    unique_values = {
        str(value).strip().lower()
        for value in series.dropna().unique()
    }

    accepted_binary_sets = (
        {"true", "false"},
        {"yes", "no"},
        {"y", "n"},
        {"0", "1"},
    )

    return unique_values in accepted_binary_sets


def _infer_semantic_type(column_name: str, series: pd.Series) -> str:
    """
    Assign a practical semantic type used by the analytics application.

    Possible values:
    - identifier
    - boolean
    - datetime
    - numeric
    - categorical
    - text
    - unknown
    """

    if _looks_like_identifier(column_name, series):
        return "identifier"

    if _looks_like_boolean(series):
        return "boolean"

    if _looks_like_date(series):
        return "datetime"

    if is_numeric_dtype(series):
        return "numeric"

    if is_string_dtype(series) or series.dtype == "object":
        non_null_values = series.dropna().astype(str)

        if non_null_values.empty:
            return "unknown"

        unique_count = non_null_values.nunique()
        average_length = non_null_values.str.len().mean()

        # Longer, mostly unique values are more likely to be free-form text.
        if (
            average_length >= TEXT_AVERAGE_LENGTH_THRESHOLD
            and unique_count / len(non_null_values) > 0.50
        ):
            return "text"

        return "categorical"

    return "unknown"


# ---------------------------------------------------------------------------
# Public profiling functions
# ---------------------------------------------------------------------------

def profile_column(column_name: str, series: pd.Series) -> dict[str, Any]:
    """Create a structured profile for one DataFrame column."""

    row_count = len(series)
    missing_count = int(series.isna().sum())
    non_missing_count = row_count - missing_count
    unique_count = int(series.nunique(dropna=True))

    column_profile: dict[str, Any] = {
        "name": column_name,
        "pandas_type": str(series.dtype),
        "semantic_type": _infer_semantic_type(column_name, series),
        "missing_count": missing_count,
        "missing_percentage": round(
            (missing_count / row_count * 100) if row_count else 0.0,
            2,
        ),
        "unique_count": unique_count,
        "sample_values": _get_sample_values(series),
    }

    if is_numeric_dtype(series) and not is_bool_dtype(series):
        numeric_series = pd.to_numeric(series, errors="coerce")

        column_profile["numeric_summary"] = {
            "minimum": _make_json_safe(numeric_series.min()),
            "maximum": _make_json_safe(numeric_series.max()),
            "mean": _make_json_safe(numeric_series.mean()),
            "median": _make_json_safe(numeric_series.median()),
        }

    if non_missing_count > 0 and unique_count <= 20:
        value_counts = series.value_counts(dropna=True).head(10)

        column_profile["top_values"] = {
            str(_make_json_safe(value)): int(count)
            for value, count in value_counts.items()
        }

    return column_profile


def profile_dataframe(dataframe: pd.DataFrame) -> dict[str, Any]:
    """
    Create a complete structured profile of a DataFrame.

    Parameters
    ----------
    dataframe:
        The uploaded CSV represented as a pandas DataFrame.

    Returns
    -------
    dict
        JSON-compatible dataset profile.
    """

    if dataframe.empty:
        raise ValueError("Cannot profile an empty dataset.")

    column_profiles = [
        profile_column(str(column_name), dataframe[column_name])
        for column_name in dataframe.columns
    ]

    semantic_type_counts: dict[str, int] = {}

    for column in column_profiles:
        semantic_type = column["semantic_type"]
        semantic_type_counts[semantic_type] = (
            semantic_type_counts.get(semantic_type, 0) + 1
        )

    duplicate_rows = int(dataframe.duplicated().sum())
    total_cells = int(dataframe.shape[0] * dataframe.shape[1])
    missing_cells = int(dataframe.isna().sum().sum())

    warnings: list[str] = []

    if duplicate_rows:
        warnings.append(
            f"The dataset contains {duplicate_rows:,} duplicate rows."
        )

    if total_cells and missing_cells / total_cells > 0.20:
        warnings.append(
            "More than 20% of all cells in the dataset are missing."
        )

    if not any(
        column["semantic_type"] == "numeric"
        for column in column_profiles
    ):
        warnings.append(
            "No numeric columns were detected, which may limit charting "
            "and machine-learning options."
        )

    return {
        "dataset_summary": {
            "row_count": int(dataframe.shape[0]),
            "column_count": int(dataframe.shape[1]),
            "duplicate_row_count": duplicate_rows,
            "missing_cell_count": missing_cells,
            "missing_cell_percentage": round(
                (missing_cells / total_cells * 100) if total_cells else 0.0,
                2,
            ),
            "semantic_type_counts": semantic_type_counts,
        },
        "columns": column_profiles,
        "warnings": warnings,
    }