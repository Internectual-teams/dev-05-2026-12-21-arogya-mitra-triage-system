"""Data Quality & Services: Patient intake cleaning for Arogya Mitra Triage System.

Ticket: PY-0002-W5-03 (Sahyadri Regional Hospital Network - Team-gamma)
"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

_GENDER_MAP = {
    "m": "M",
    "male": "M",
    "f": "F",
    "female": "F",
    "o": "O",
    "other": "O",
    "non-binary": "O",
}

_DEPARTMENT_MAP = {
    "ed": "Emergency",
    "emergency": "Emergency",
    "er": "Emergency",
    "opd": "OPD",
    "outpatient": "OPD",
    "cardiology": "Cardiology",
    "pediatrics": "Pediatrics",
    "orthopedics": "Orthopedics",
    "general": "General",
}

_TIMESTAMP_FORMATS = (
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%d-%m-%Y %H:%M",
    "%Y-%m-%d",
)


def _clean_text(value: Any) -> str:
    """Strip HTML tags, control characters, and collapse whitespace."""
    if value is None:
        return ""
    text = str(value)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _CONTROL_CHAR_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _parse_int_in_range(value: Any, min_val: int, max_val: int) -> int | None:
    """Parse an integer within [min_val, max_val], returning None if invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None
    if min_val <= parsed <= max_val:
        return parsed
    return None


def _parse_float_in_range(
    value: Any, min_val: float, max_val: float, decimals: int = 1
) -> float | None:
    """Parse a float within [min_val, max_val], returning None if invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(str(value).strip())
    except (ValueError, TypeError):
        return None
    if min_val <= parsed <= max_val:
        return round(parsed, decimals)
    return None


def normalize_timestamp(value: Any) -> str | None:
    """Normalize supported date/time strings to ISO-8601 (YYYY-MM-DDTHH:MM:SS)."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None

    # Handle ISO strings with trailing Z or timezone offset cleanly
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt.replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%S")
    except ValueError:
        pass

    for fmt in _TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(raw, fmt).strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue
    return None


def clean_patient_record(record: dict[str, Any]) -> dict[str, Any]:
    """Clean and normalize a single patient intake record without mutating input.

    Raises:
        ValueError: If record is not a dict or lacks a non-empty patient_id.
    """
    if not isinstance(record, dict):
        raise ValueError("Patient record must be a dictionary.")

    raw = deepcopy(record)
    patient_id = _clean_text(raw.get("patient_id")).upper()
    if not patient_id:
        raise ValueError("Missing required field: patient_id")

    flags: list[str] = []

    raw_name = _clean_text(raw.get("name"))
    if not raw_name or raw_name.lower() == "unknown":
        name = "Unknown"
        flags.append("missing_name")
    else:
        name = raw_name.title()

    raw_gender = _clean_text(raw.get("gender")).lower()
    gender = _GENDER_MAP.get(raw_gender, "U")

    raw_dept = _clean_text(raw.get("department")).lower()
    department = _DEPARTMENT_MAP.get(raw_dept, raw_dept.title() if raw_dept else "General")

    age = _parse_int_in_range(raw.get("age"), 0, 120)
    if age is None:
        flags.append("invalid_age")

    heart_rate = _parse_int_in_range(raw.get("heart_rate"), 20, 250)
    if heart_rate is None:
        flags.append("invalid_heart_rate")

    systolic_bp = _parse_int_in_range(raw.get("systolic_bp"), 40, 300)
    if systolic_bp is None:
        flags.append("invalid_systolic_bp")

    temperature_c = _parse_float_in_range(raw.get("temperature_c"), 30.0, 45.0)
    if temperature_c is None:
        flags.append("invalid_temperature_c")

    spo2 = _parse_int_in_range(raw.get("spo2"), 50, 100)
    if spo2 is None:
        flags.append("invalid_spo2")

    intake_time = normalize_timestamp(raw.get("intake_time"))
    if intake_time is None:
        flags.append("invalid_intake_time")

    triage_notes = _clean_text(raw.get("triage_notes"))

    return {
        "patient_id": patient_id,
        "name": name,
        "age": age,
        "gender": gender,
        "department": department,
        "heart_rate": heart_rate,
        "systolic_bp": systolic_bp,
        "temperature_c": temperature_c,
        "spo2": spo2,
        "intake_time": intake_time,
        "triage_notes": triage_notes,
        "data_quality_flags": sorted(set(flags)),
    }


def clean_intake_batch(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clean a batch of patient records, skipping invalid IDs and deduplicating.

    When duplicate patient_id entries exist, keeps the record with the latest
    valid intake_time (or the latest seen entry if timestamps are missing/equal).
    """
    deduped: dict[str, dict[str, Any]] = {}

    for rec in records:
        try:
            cleaned = clean_patient_record(rec)
        except ValueError:
            continue

        pid = cleaned["patient_id"]
        existing = deduped.get(pid)
        if existing is None:
            deduped[pid] = cleaned
            continue

        new_ts = cleaned["intake_time"] or ""
        old_ts = existing["intake_time"] or ""
        if new_ts >= old_ts:
            deduped[pid] = cleaned

    return [deduped[pid] for pid in sorted(deduped)]


def load_raw_intake_json(filepath: str | Path) -> list[dict[str, Any]]:
    """Load raw patient intake records from a JSON file."""
    path = Path(filepath)
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("Raw intake JSON must contain a list of records.")
    return data


def save_cleaned_intake_json(filepath: str | Path, records: list[dict[str, Any]]) -> Path:
    """Write cleaned patient intake records to a JSON file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2)
    return path


def process_intake_file(input_path: str | Path, output_path: str | Path) -> dict[str, int]:
    """Load raw intake JSON, clean records, save output, and return summary counts."""
    raw_records = load_raw_intake_json(input_path)
    cleaned_records = clean_intake_batch(raw_records)
    save_cleaned_intake_json(output_path, cleaned_records)
    return {
        "total_raw": len(raw_records),
        "cleaned_count": len(cleaned_records),
        "skipped_or_merged": len(raw_records) - len(cleaned_records),
    }
