"""Pytest suite for PY-0002-W5-04: Data Validation Schema Enforcement."""

from __future__ import annotations

from pathlib import Path
import time

import pandas as pd
import pytest

from cleaning_pipeline import main, run_cleaning_pipeline
from schema_validator import (
    CLEANED_INTAKE_SCHEMA,
    SchemaValidationError,
    benchmark_validation,
    generate_sample_intake_df,
    validate_cleaned_intake,
)


def test_valid_dataframe_passes() -> None:
    df = generate_sample_intake_df(num_rows=5)
    result = validate_cleaned_intake(df)
    assert len(result) == 5
    assert list(result.columns) == list(CLEANED_INTAKE_SCHEMA.keys())


def test_valid_csv_file_passes(tmp_path: Path) -> None:
    csv_path = tmp_path / "cleaned_intake.csv"
    df = generate_sample_intake_df(num_rows=5)
    df.to_csv(csv_path, index=False)

    result = validate_cleaned_intake(csv_path)
    assert len(result) == 5


def test_missing_column_raises_descriptive_error() -> None:
    df = generate_sample_intake_df(num_rows=3).drop(columns=["spo2", "triage_level"])
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_cleaned_intake(df)

    msg = str(exc_info.value)
    assert "Missing required column(s)" in msg
    assert "spo2" in msg
    assert "triage_level" in msg


def test_extra_column_raises_descriptive_error() -> None:
    df = generate_sample_intake_df(num_rows=3)
    df["unexpected_col"] = "extra"
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_cleaned_intake(df)

    msg = str(exc_info.value)
    assert "Unexpected extra column(s)" in msg
    assert "unexpected_col" in msg


def test_wrong_data_types_raise_descriptive_error() -> None:
    df = generate_sample_intake_df(num_rows=3)
    df["age"] = ["forty", "fifty", "sixty"]  # expected int
    df["temperature_c"] = ["hot", "normal", "fever"]  # expected float
    df["patient_id"] = [101, 102, 103]  # expected string

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_cleaned_intake(df)

    msg = str(exc_info.value)
    assert "Column 'age' type mismatch" in msg
    assert "Column 'temperature_c' type mismatch" in msg
    assert "Column 'patient_id' type mismatch" in msg


def test_null_values_in_non_nullable_column_fail() -> None:
    df = generate_sample_intake_df(num_rows=3)
    df.loc[1, "chief_complaint"] = None

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_cleaned_intake(df)

    assert "Column 'chief_complaint' contains 1 null/missing value(s)" in str(exc_info.value)


def test_empty_csv_and_missing_file_fail(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        validate_cleaned_intake(missing)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(SchemaValidationError, match="completely empty"):
        validate_cleaned_intake(empty_csv)


def test_pipeline_integration_valid_and_invalid(tmp_path: Path) -> None:
    output_csv = tmp_path / "cleaned_intake.csv"
    valid_raw = generate_sample_intake_df(num_rows=4)
    # Add whitespace to verify cleaning + validation integration
    valid_raw.loc[0, "gender"] = " M "

    result = run_cleaning_pipeline(output_path=output_csv, raw_df=valid_raw)
    assert output_csv.exists()
    assert len(result) == 4
    assert result.loc[0, "gender"] == "M"

    # Invalid raw data must halt pipeline and NOT overwrite output
    invalid_raw = generate_sample_intake_df(num_rows=4).drop(columns=["heart_rate"])
    bad_output = tmp_path / "should_not_exist.csv"
    with pytest.raises(SchemaValidationError, match="heart_rate"):
        run_cleaning_pipeline(output_path=bad_output, raw_df=invalid_raw)
    assert not bad_output.exists()


def test_cli_halts_with_nonzero_exit_on_invalid_input(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad_raw.csv"
    out_csv = tmp_path / "cleaned_intake.csv"
    generate_sample_intake_df(num_rows=2).drop(columns=["age"]).to_csv(bad_csv, index=False)

    exit_code = main(["--input", str(bad_csv), "--output", str(out_csv)])
    assert exit_code == 1
    assert not out_csv.exists()


def test_performance_1000_rows() -> None:
    df = generate_sample_intake_df(num_rows=1000)
    start = time.perf_counter()
    validated = validate_cleaned_intake(df)
    elapsed = time.perf_counter() - start

    assert len(validated) == 1000
    assert elapsed < 1.0, f"1000-row validation took too long: {elapsed:.3f}s"

    perf_summary = benchmark_validation(num_rows=1000)
    assert perf_summary["rows_validated"] == 1000
    assert perf_summary["passed"] is True
