"""Unit tests for cleaner.py (PY-0002-W5-03: Data Quality & Services).

Sahyadri Regional Hospital Network - Arogya Mitra Triage System.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from data_service.cleaner import (
    clean_intake_batch,
    clean_patient_record,
    load_raw_intake_json,
    normalize_timestamp,
    process_intake_file,
    save_cleaned_intake_json,
)


# ---------------------------------------------------------------------------
# Fixtures for raw patient intake data
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_raw_record() -> dict:
    """Return a messy-but-valid raw patient intake record."""
    return {
        "patient_id": "  sr-1042  ",
        "name": "  jeswanth   kumar  ",
        "age": "34",
        "gender": " Male ",
        "department": "ed",
        "heart_rate": 88,
        "systolic_bp": "122",
        "temperature_c": "37.24",
        "spo2": 98,
        "intake_time": "2026-12-24 14:30:00",
        "triage_notes": "  Patient reports   mild chest discomfort. ",
    }


@pytest.fixture
def missing_fields_record() -> dict:
    """Return a record with missing/null optional fields and vitals."""
    return {
        "patient_id": "SR-2001",
        "name": "   ",
        "age": None,
        "gender": "",
        "department": None,
        "heart_rate": None,
        "systolic_bp": None,
        "temperature_c": None,
        "spo2": None,
        "intake_time": "",
        "triage_notes": None,
    }


@pytest.fixture
def invalid_vitals_record() -> dict:
    """Return a record containing out-of-range and non-numeric vitals."""
    return {
        "patient_id": "sr-3009",
        "name": "Anita Sharma",
        "age": 155,
        "gender": "female",
        "department": "cardiology",
        "heart_rate": "N/A",
        "systolic_bp": 450,
        "temperature_c": "invalid-temp",
        "spo2": True,
        "intake_time": "not-a-date",
        "triage_notes": "High risk referral",
    }


@pytest.fixture
def xss_and_control_chars_record() -> dict:
    """Return a record with HTML tags and control characters in triage notes."""
    return {
        "patient_id": "sr-4010",
        "name": "Rohan Verma",
        "age": 45,
        "gender": "non-binary",
        "department": "opd",
        "heart_rate": 76,
        "systolic_bp": 118,
        "temperature_c": 36.8,
        "spo2": 99,
        "intake_time": "24/12/2026 09:15",
        "triage_notes": "<script>alert(1)</script><b>Fever</b>\x00\tfor 2 days\n\n",
    }


@pytest.fixture
def raw_intake_batch(
    valid_raw_record: dict,
    missing_fields_record: dict,
) -> list[dict]:
    """Return a batch with duplicate patient IDs, valid rows, and an invalid row."""
    older_duplicate = dict(valid_raw_record)
    older_duplicate["intake_time"] = "2026-12-24 10:00:00"
    older_duplicate["heart_rate"] = 72

    newer_duplicate = dict(valid_raw_record)
    newer_duplicate["intake_time"] = "2026-12-24 16:45:00"
    newer_duplicate["heart_rate"] = 104

    invalid_no_id = {"patient_id": "   ", "name": "Ghost Patient"}

    return [older_duplicate, invalid_no_id, missing_fields_record, newer_duplicate]


# ---------------------------------------------------------------------------
# Unit tests covering distinct data quality issues
# ---------------------------------------------------------------------------


def test_clean_valid_record_normalizes_whitespace_and_casing(
    valid_raw_record: dict,
) -> None:
    cleaned = clean_patient_record(valid_raw_record)

    assert cleaned["patient_id"] == "SR-1042"
    assert cleaned["name"] == "Jeswanth Kumar"
    assert cleaned["age"] == 34
    assert cleaned["gender"] == "M"
    assert cleaned["department"] == "Emergency"
    assert cleaned["heart_rate"] == 88
    assert cleaned["systolic_bp"] == 122
    assert cleaned["temperature_c"] == 37.2
    assert cleaned["spo2"] == 98
    assert cleaned["intake_time"] == "2026-12-24T14:30:00"
    assert cleaned["triage_notes"] == "Patient reports mild chest discomfort."
    assert cleaned["data_quality_flags"] == []


def test_clean_missing_and_null_fields_sets_defaults_and_flags(
    missing_fields_record: dict,
) -> None:
    cleaned = clean_patient_record(missing_fields_record)

    assert cleaned["name"] == "Unknown"
    assert cleaned["gender"] == "U"
    assert cleaned["department"] == "General"
    assert cleaned["age"] is None
    assert cleaned["heart_rate"] is None
    assert cleaned["systolic_bp"] is None
    assert cleaned["temperature_c"] is None
    assert cleaned["spo2"] is None
    assert cleaned["intake_time"] is None
    assert cleaned["triage_notes"] == ""
    assert cleaned["data_quality_flags"] == [
        "invalid_age",
        "invalid_heart_rate",
        "invalid_intake_time",
        "invalid_spo2",
        "invalid_systolic_bp",
        "invalid_temperature_c",
        "missing_name",
    ]


@pytest.mark.parametrize(
    "bad_record",
    [
        {"patient_id": None, "name": "Test"},
        {"patient_id": "", "name": "Test"},
        {"patient_id": "   ", "name": "Test"},
        "not-a-dict",
    ],
)
def test_clean_missing_patient_id_or_invalid_type_raises_value_error(
    bad_record: object,
) -> None:
    with pytest.raises(ValueError):
        clean_patient_record(bad_record)  # type: ignore[arg-type]


def test_clean_out_of_range_and_non_numeric_vitals(
    invalid_vitals_record: dict,
) -> None:
    cleaned = clean_patient_record(invalid_vitals_record)

    assert cleaned["patient_id"] == "SR-3009"
    assert cleaned["gender"] == "F"
    assert cleaned["department"] == "Cardiology"
    assert cleaned["age"] is None
    assert cleaned["heart_rate"] is None
    assert cleaned["systolic_bp"] is None
    assert cleaned["temperature_c"] is None
    assert cleaned["spo2"] is None
    assert cleaned["intake_time"] is None
    assert set(cleaned["data_quality_flags"]) == {
        "invalid_age",
        "invalid_heart_rate",
        "invalid_intake_time",
        "invalid_spo2",
        "invalid_systolic_bp",
        "invalid_temperature_c",
    }


def test_clean_out_of_range_temperature_returns_none(
    valid_raw_record: dict,
) -> None:
    valid_raw_record["temperature_c"] = 22.5
    cleaned = clean_patient_record(valid_raw_record)

    assert cleaned["temperature_c"] is None
    assert "invalid_temperature_c" in cleaned["data_quality_flags"]


def test_clean_sanitizes_html_and_control_characters_in_triage_notes(
    xss_and_control_chars_record: dict,
) -> None:
    cleaned = clean_patient_record(xss_and_control_chars_record)

    assert cleaned["gender"] == "O"
    assert cleaned["department"] == "OPD"
    assert cleaned["intake_time"] == "2026-12-24T09:15:00"
    assert cleaned["triage_notes"] == "alert(1) Fever for 2 days"
    assert "<script>" not in cleaned["triage_notes"]
    assert "\x00" not in cleaned["triage_notes"]


@pytest.mark.parametrize(
    ("raw_ts", "expected"),
    [
        ("2026-12-24T08:05:00Z", "2026-12-24T08:05:00"),
        ("24-12-2026 08:05", "2026-12-24T08:05:00"),
        ("2026-12-24", "2026-12-24T00:00:00"),
        ("invalid", None),
        (None, None),
    ],
)
def test_normalize_timestamp_formats(raw_ts: str | None, expected: str | None) -> None:
    assert normalize_timestamp(raw_ts) == expected


def test_clean_record_is_idempotent_and_does_not_mutate_input(
    valid_raw_record: dict,
) -> None:
    snapshot = dict(valid_raw_record)
    first_pass = clean_patient_record(valid_raw_record)
    second_pass = clean_patient_record(first_pass)

    assert valid_raw_record == snapshot
    assert first_pass == second_pass


def test_clean_intake_batch_deduplicates_and_skips_invalid(
    raw_intake_batch: list[dict],
) -> None:
    cleaned_batch = clean_intake_batch(raw_intake_batch)

    assert len(cleaned_batch) == 2
    assert [r["patient_id"] for r in cleaned_batch] == ["SR-1042", "SR-2001"]
    # Latest duplicate (16:45:00, heart_rate=104) must win over 10:00:00
    assert cleaned_batch[0]["intake_time"] == "2026-12-24T16:45:00"
    assert cleaned_batch[0]["heart_rate"] == 104
    # Idempotency on batch
    assert clean_intake_batch(cleaned_batch) == cleaned_batch


# ---------------------------------------------------------------------------
# File system operation tests (mocked & isolated)
# ---------------------------------------------------------------------------


def test_load_raw_intake_json_with_mocked_open(valid_raw_record: dict) -> None:
    payload = json.dumps([valid_raw_record])
    m_open = mock_open(read_data=payload)

    with patch("builtins.open", m_open):
        records = load_raw_intake_json("fake_dir/raw_intake.json")

    m_open.assert_called_once_with(Path("fake_dir/raw_intake.json"), "r", encoding="utf-8")
    assert records == [valid_raw_record]


def test_load_raw_intake_json_raises_on_non_list_or_missing_file() -> None:
    m_open = mock_open(read_data=json.dumps({"not": "a list"}))
    with patch("builtins.open", m_open):
        with pytest.raises(ValueError, match="list of records"):
            load_raw_intake_json("bad_shape.json")

    with patch("builtins.open", side_effect=FileNotFoundError("no such file")):
        with pytest.raises(FileNotFoundError):
            load_raw_intake_json("missing.json")


def test_save_cleaned_intake_json_with_mocked_filesystem(
    valid_raw_record: dict,
) -> None:
    cleaned = [clean_patient_record(valid_raw_record)]
    m_open = mock_open()

    with patch("pathlib.Path.mkdir") as mock_mkdir, patch("builtins.open", m_open):
        out_path = save_cleaned_intake_json("out/cleaned.json", cleaned)

    mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)
    m_open.assert_called_once_with(Path("out/cleaned.json"), "w", encoding="utf-8")
    written_data = "".join(
        call.args[0] for call in m_open().write.call_args_list
    )
    assert json.loads(written_data) == cleaned
    assert out_path == Path("out/cleaned.json")


def test_process_intake_file_end_to_end_mocked_io(
    raw_intake_batch: list[dict],
) -> None:
    with (
        patch("data_service.cleaner.load_raw_intake_json", return_value=raw_intake_batch) as mock_load,
        patch("data_service.cleaner.save_cleaned_intake_json") as mock_save,
    ):
        summary = process_intake_file("in.json", "out.json")

    mock_load.assert_called_once_with("in.json")
    mock_save.assert_called_once()
    saved_records = mock_save.call_args.args[1]
    assert len(saved_records) == 2
    assert summary == {
        "total_raw": 4,
        "cleaned_count": 2,
        "skipped_or_merged": 2,
    }


def test_process_intake_file_with_tmp_path(
    tmp_path: Path, raw_intake_batch: list[dict]
) -> None:
    in_file = tmp_path / "raw.json"
    out_file = tmp_path / "nested" / "cleaned.json"
    in_file.write_text(json.dumps(raw_intake_batch), encoding="utf-8")

    summary = process_intake_file(in_file, out_file)

    assert out_file.exists()
    persisted = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(persisted) == 2
    assert summary["cleaned_count"] == 2

