"""Schema validation for Arogya Mitra Triage System (`cleaned_intake.csv`).

Ticket: PY-0002-W5-04
Team: Team-gamma | Part: Data Quality & Services
Author: Jeswanth Kumar (Python Developer)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import time

import pandas as pd
from pandas.api import types as ptypes


class SchemaValidationError(ValueError):
    """Raised when `cleaned_intake.csv` violates the expected data contract."""


@dataclass(frozen=True)
class ColumnSpec:
    """Contract specification for a single column in `cleaned_intake.csv`."""

    expected_type: str  # One of: "string", "int", "float", "datetime"
    nullable: bool = False


# Canonical data contract for `cleaned_intake.csv`
CLEANED_INTAKE_SCHEMA: dict[str, ColumnSpec] = {
    "patient_id": ColumnSpec(expected_type="string", nullable=False),
    "age": ColumnSpec(expected_type="int", nullable=False),
    "gender": ColumnSpec(expected_type="string", nullable=False),
    "heart_rate": ColumnSpec(expected_type="int", nullable=False),
    "systolic_bp": ColumnSpec(expected_type="int", nullable=False),
    "diastolic_bp": ColumnSpec(expected_type="int", nullable=False),
    "temperature_c": ColumnSpec(expected_type="float", nullable=False),
    "spo2": ColumnSpec(expected_type="int", nullable=False),
    "chief_complaint": ColumnSpec(expected_type="string", nullable=False),
    "arrival_timestamp": ColumnSpec(expected_type="datetime", nullable=False),
    "triage_level": ColumnSpec(expected_type="string", nullable=False),
}


def _check_series_type(series: pd.Series, expected_type: str) -> str | None:
    """Return an error description if `series` does not match `expected_type`, else None."""
    non_null = series.dropna()

    if expected_type == "int":
        if ptypes.is_bool_dtype(series):
            return f"expected integer, got boolean ({series.dtype})"
        if ptypes.is_integer_dtype(series):
            return None
        if ptypes.is_float_dtype(series):
            if len(non_null) > 0 and (non_null % 1 == 0).all():
                return None
            return f"expected integer, got non-integer float ({series.dtype})"
        return f"expected integer, got {series.dtype}"

    if expected_type == "float":
        if ptypes.is_bool_dtype(series):
            return f"expected float/numeric, got boolean ({series.dtype})"
        if ptypes.is_float_dtype(series) or ptypes.is_integer_dtype(series):
            return None
        return f"expected float/numeric, got {series.dtype}"

    if expected_type == "string":
        if ptypes.is_string_dtype(series) or ptypes.is_object_dtype(series):
            # Ensure non-null entries are actually strings (not numbers/dicts/etc.)
            if len(non_null) > 0 and not non_null.map(lambda v: isinstance(v, str)).all():
                bad_types = sorted({type(v).__name__ for v in non_null if not isinstance(v, str)})
                return f"expected string values, found {', '.join(bad_types)}"
            return None
        return f"expected string, got {series.dtype}"

    if expected_type == "datetime":
        if ptypes.is_datetime64_any_dtype(series):
            return None
        if len(non_null) == 0:
            return None
        try:
            pd.to_datetime(non_null, format="ISO8601", errors="raise")
            return None
        except (ValueError, TypeError):
            try:
                pd.to_datetime(non_null, errors="raise")
                return None
            except (ValueError, TypeError) as exc:
                return f"expected ISO/parseable datetime, got invalid values ({exc})"

    return f"unsupported schema type '{expected_type}'"


def validate_cleaned_intake(
    source: pd.DataFrame | str | Path,
    schema: Mapping[str, ColumnSpec] = CLEANED_INTAKE_SCHEMA,
    *,
    require_non_empty: bool = True,
) -> pd.DataFrame:
    """Validate that `source` (`cleaned_intake.csv` or DataFrame) matches the schema contract.

    Checks:
    1. File exists and is readable as CSV (when a path is provided).
    2. Dataset is non-empty (if `require_non_empty=True`).
    3. Exact column names match (reports missing and unexpected columns).
    4. Nullability constraints per column.
    5. Data types per column.

    Raises:
        FileNotFoundError: If `source` is a path that does not exist.
        SchemaValidationError: If any schema check fails, with a descriptive report.

    Returns:
        The validated pandas DataFrame.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Cleaned intake file not found: {path}")
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError as exc:
            raise SchemaValidationError(
                f"Schema validation failed for '{path}': CSV file is completely empty."
            ) from exc
        except Exception as exc:
            raise SchemaValidationError(
                f"Schema validation failed while reading '{path}': {exc}"
            ) from exc
    elif isinstance(source, pd.DataFrame):
        df = source
    else:
        raise TypeError(
            f"Expected DataFrame, str, or Path for `source`, got {type(source).__name__}."
        )

    errors: list[str] = []

    if require_non_empty and df.empty:
        errors.append("Dataset contains 0 rows; at least 1 row is required.")

    actual_cols = list(df.columns)
    expected_cols = list(schema.keys())

    missing_cols = [col for col in expected_cols if col not in actual_cols]
    extra_cols = [col for col in actual_cols if col not in expected_cols]

    if missing_cols:
        errors.append(f"Missing required column(s): {', '.join(missing_cols)}")
    if extra_cols:
        errors.append(f"Unexpected extra column(s): {', '.join(extra_cols)}")

    # Validate types and nullability for all expected columns present in df
    for col, spec in schema.items():
        if col not in df.columns:
            continue

        series = df[col]
        null_count = int(series.isna().sum())
        if not spec.nullable and null_count > 0:
            errors.append(
                f"Column '{col}' contains {null_count} null/missing value(s) "
                f"but is marked non-nullable."
            )

        type_error = _check_series_type(series, spec.expected_type)
        if type_error is not None:
            errors.append(f"Column '{col}' type mismatch: {type_error}")

    if errors:
        formatted = "\n  - ".join(errors)
        raise SchemaValidationError(
            f"Schema validation failed for cleaned_intake contract "
            f"({len(errors)} issue(s) found):\n  - {formatted}"
        )

    return df


def generate_sample_intake_df(num_rows: int = 1000) -> pd.DataFrame:
    """Generate a valid synthetic `cleaned_intake` DataFrame with `num_rows` rows."""
    complaints = ["Chest pain", "High fever", "Shortness of breath", "Minor laceration"]
    triage_levels = ["HIGH", "MEDIUM", "LOW"]
    genders = ["M", "F", "O"]

    rows: list[dict[str, Any]] = []
    for i in range(num_rows):
        rows.append(
            {
                "patient_id": f"PAT-{10000 + i}",
                "age": 20 + (i % 65),
                "gender": genders[i % len(genders)],
                "heart_rate": 68 + (i % 45),
                "systolic_bp": 110 + (i % 40),
                "diastolic_bp": 70 + (i % 25),
                "temperature_c": round(36.5 + (i % 25) * 0.1, 1),
                "spo2": 93 + (i % 7),
                "chief_complaint": complaints[i % len(complaints)],
                "arrival_timestamp": f"2026-12-25T10:{(i % 60):02d}:00+05:30",
                "triage_level": triage_levels[i % len(triage_levels)],
            }
        )
    return pd.DataFrame(rows)


def benchmark_validation(num_rows: int = 1000) -> dict[str, Any]:
    """Run a performance check of `validate_cleaned_intake` on `num_rows` rows."""
    df = generate_sample_intake_df(num_rows=num_rows)
    start = time.perf_counter()
    validated = validate_cleaned_intake(df)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return {
        "rows_validated": len(validated),
        "elapsed_ms": round(elapsed_ms, 3),
        "passed": len(validated) == num_rows,
    }
