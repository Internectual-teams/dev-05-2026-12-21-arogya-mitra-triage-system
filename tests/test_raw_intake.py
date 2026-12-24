"""Tests for PY-0002-W5-01 raw patient intake dataset generation."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from data_service.generator import COLUMNS, DEFAULT_OUTPUT_PATH, generate_raw_intake_csv


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames is not None
        return list(reader.fieldnames), list(reader)


def test_raw_intake_csv_exists_and_meets_acceptance_criteria() -> None:
    """Verify the committed data_service/raw_intake.csv satisfies all acceptance criteria."""
    assert DEFAULT_OUTPUT_PATH.exists(), "data_service/raw_intake.csv must exist"

    fieldnames, rows = _read_csv_rows(DEFAULT_OUTPUT_PATH)

    # AC 4: Exact required columns
    assert fieldnames == COLUMNS

    # AC 2: Contains at least 50 rows
    assert len(rows) >= 50

    # AC 3a: Includes exact duplicate rows
    row_tuples = [tuple(row.items()) for row in rows]
    duplicate_count = sum(count - 1 for count in Counter(row_tuples).values() if count > 1)
    assert duplicate_count >= 1, "Dataset must include duplicate rows"

    # AC 3b: Includes missing values in 'symptoms' column
    missing_symptoms = [row for row in rows if row["symptoms"].strip() == ""]
    assert len(missing_symptoms) >= 1, "Dataset must include missing values in symptoms"

    # AC 3c: Includes formatting errors in 'age' column (e.g., 'forty-five')
    malformed_ages = [row["age"] for row in rows if not row["age"].isdigit()]
    assert len(malformed_ages) >= 1, "Dataset must include formatting errors in age"
    assert any(not age.strip().isdigit() for age in malformed_ages), (
        "Dataset should include non-numeric age formatting errors such as 'forty-five'"
    )

    # Verify valid rows are also present with expected domain values
    valid_rows = [
        row
        for row in rows
        if row["age"].isdigit()
        and row["symptoms"].strip() != ""
        and row["vitals_binary"] in {"0", "1"}
        and row["urgency_label"] in {"High", "Medium", "Low"}
    ]
    assert len(valid_rows) >= 30, "Dataset should contain a majority of valid rows"


def test_generator_is_deterministic_and_writes_custom_path(tmp_path: Path) -> None:
    """Verify generate_raw_intake_csv produces identical output for the same seed."""
    first = generate_raw_intake_csv(tmp_path / "first.csv", num_unique_rows=50, num_duplicates=5, seed=42)
    second = generate_raw_intake_csv(tmp_path / "second.csv", num_unique_rows=50, num_duplicates=5, seed=42)

    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")
