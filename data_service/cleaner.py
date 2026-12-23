"""Modular data cleaning pipeline for Arogya Mitra Triage System.

Sanitizes raw patient intake CSV records by standardizing columns, removing
duplicates, safely casting types (handling invalid ages and numeric vitals),
and imputing or normalizing missing values (such as empty symptoms).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd

_MISSING_TEXT_TOKENS = {"", "na", "n/a", "null", "none", "nan", "unknown"}
_NUMERIC_VITAL_COLUMNS = ("heart_rate", "temperature_c", "spo2", "systolic_bp")
_MAX_VALID_AGE = 120


def parse_age(value: Any) -> int | None:
    """Parse an age value into a valid integer in [0, 120], or None if invalid."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return None

    text = str(value).strip()
    if text.lower() in _MISSING_TEXT_TOKENS:
        return None

    try:
        numeric = float(text)
    except ValueError:
        return None

    if pd.isna(numeric) or not numeric.is_integer():
        return None

    age = int(numeric)
    if age < 0 or age > _MAX_VALID_AGE:
        return None
    return age


def normalize_symptoms(value: Any) -> str:
    """Normalize symptom text; return 'unspecified' when empty or missing."""
    if value is None or pd.isna(value):
        return "unspecified"

    text = re.sub(r"\s+", " ", str(value)).strip()
    if text.lower() in _MISSING_TEXT_TOKENS:
        return "unspecified"

    parts = [part.strip().lower() for part in text.split(",") if part.strip()]
    return ", ".join(parts) if parts else "unspecified"


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with stripped, lowercase snake_case column names."""
    result = df.copy()
    result.columns = [
        re.sub(r"\s+", "_", str(col).strip().lower()) for col in result.columns
    ]
    return result


def load_raw_data(input_path: str | Path) -> pd.DataFrame:
    """Load raw patient intake CSV as strings so type casting is explicit."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw intake file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=True)


def remove_duplicates(
    df: pd.DataFrame, subset: list[str] | None = None
) -> pd.DataFrame:
    """Remove duplicate patient records while preserving the first occurrence."""
    result = df.copy()
    if "patient_id" in result.columns:
        result["patient_id"] = result["patient_id"].apply(
            lambda v: v.strip() if isinstance(v, str) else v
        )

    dedup_subset = subset
    if dedup_subset is None and "patient_id" in result.columns:
        dedup_subset = ["patient_id"]

    if dedup_subset is not None:
        # Keep rows with missing IDs separate for handle_missing_values to drop cleanly.
        has_valid_id = result[dedup_subset].notna().all(axis=1)
        valid_rows = result[has_valid_id].drop_duplicates(
            subset=dedup_subset, keep="first"
        )
        invalid_rows = result[~has_valid_id]
        result = pd.concat([valid_rows, invalid_rows], ignore_index=True)
    else:
        result = result.drop_duplicates(keep="first").reset_index(drop=True)

    return result.reset_index(drop=True)


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast age to nullable Int64 and numeric vitals to float64 safely."""
    result = df.copy()

    if "age" in result.columns:
        result["age"] = pd.Series(
            [parse_age(v) for v in result["age"]],
            index=result.index,
            dtype="Int64",
        )

    for col in _NUMERIC_VITAL_COLUMNS:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    if "gender" in result.columns:
        result["gender"] = (
            result["gender"]
            .fillna("U")
            .astype(str)
            .str.strip()
            .str.upper()
            .replace({"": "U", "NA": "U", "N/A": "U", "NAN": "U"})
        )

    if "arrival_mode" in result.columns:
        result["arrival_mode"] = (
            result["arrival_mode"]
            .fillna("unknown")
            .astype(str)
            .str.strip()
            .replace({"": "unknown", "NA": "unknown", "N/A": "unknown"})
        )

    return result


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Drop records missing patient_id, normalize empty symptoms, and impute missing values."""
    result = df.copy()

    if "patient_id" in result.columns:
        result["patient_id"] = result["patient_id"].apply(
            lambda v: v.strip() if isinstance(v, str) else v
        )
        result = result[
            result["patient_id"].notna() & (result["patient_id"] != "")
        ].reset_index(drop=True)

    if "symptoms" in result.columns:
        result["symptoms"] = result["symptoms"].apply(normalize_symptoms)

    if "age" in result.columns:
        valid_ages = result["age"].dropna()
        fill_age = int(round(float(valid_ages.median()))) if not valid_ages.empty else 0
        result["age"] = result["age"].fillna(fill_age).astype("int64")

    for col in _NUMERIC_VITAL_COLUMNS:
        if col in result.columns:
            valid_vals = result[col].dropna()
            if not valid_vals.empty:
                result[col] = result[col].fillna(round(float(valid_vals.median()), 1))

    return result.reset_index(drop=True)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full modular cleaning sequence on an intake DataFrame."""
    cleaned = standardize_columns(df)
    cleaned = remove_duplicates(cleaned)
    cleaned = cast_types(cleaned)
    cleaned = handle_missing_values(cleaned)
    return cleaned


def save_cleaned_data(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Persist the cleaned DataFrame to CSV and return the resolved output path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run_cleaning_pipeline(
    input_path: str | Path, output_path: str | Path = "cleaned_intake.csv"
) -> pd.DataFrame:
    """Load raw CSV, apply cleaning pipeline, save cleaned_intake.csv, and return DataFrame."""
    raw_df = load_raw_data(input_path)
    cleaned_df = clean_dataframe(raw_df)
    save_cleaned_data(cleaned_df, output_path)
    return cleaned_df


if __name__ == "__main__":
    default_input = Path("raw_intake.csv")
    if default_input.exists():
        run_cleaning_pipeline(default_input, "cleaned_intake.csv")
        print("Cleaned data written to cleaned_intake.csv")
    else:
        print("No raw_intake.csv found; pass an input path to run_cleaning_pipeline().")
