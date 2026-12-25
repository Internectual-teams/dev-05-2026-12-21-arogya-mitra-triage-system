"""Data cleaning, normalization, and schema adapter for Arogya Mitra.

Bridges `data_service` intake records (e.g., cleaner.py / cleaned_intake.csv)
and raw patient symptom text to the exact 11-feature schema expected by
`ml_service.predict.get_prediction`.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

try:
    from data_service.cleaner import clean_patient_record as _repo_clean  # type: ignore
except ImportError:
    _repo_clean = None

NUM_KEYS: Tuple[str, ...] = (
    "age", "temperature", "heart_rate", "systolic_bp", "diastolic_bp",
    "spo2", "respiratory_rate", "pain_level", "chronic_condition",
)
CAT_KEYS: Tuple[str, ...] = ("gender", "symptom")
MODEL_FEATURES: Tuple[str, ...] = NUM_KEYS + CAT_KEYS

DEFAULTS: Dict[str, Any] = {
    "age": 40, "temperature": 37.0, "heart_rate": 80,
    "systolic_bp": 120, "diastolic_bp": 80, "spo2": 98,
    "respiratory_rate": 16, "pain_level": 2, "chronic_condition": 0,
    "gender": "Unknown", "symptom": "General",
}

_HTML_RE = re.compile(r"<[^>]+>")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")
_NEG_RE = re.compile(r"\b(?:no|not|denies|without|negative for)\s+(?:\w+\s+){0,2}$", re.I)

_GENDER_MAP = {"m": "Male", "male": "Male", "f": "Female", "female": "Female", "o": "Other", "other": "Other"}
_SYM_MAP = (
    ("chest pain", "Chest Pain"), ("shortness of breath", "Breathing Difficulty"),
    ("difficulty breathing", "Breathing Difficulty"), ("severe bleeding", "Severe Bleeding"),
    ("abdominal pain", "Abdominal Pain"), ("fever", "Fever"),
    ("headache", "Headache"), ("cough", "Cough"),
)
_CHRONIC = ("diabetes", "hypertension", "asthma", "copd", "heart disease", "chronic")


def clean_text(value: Any) -> str:
    """Strip HTML tags, control chars, and extra whitespace."""
    if value is None:
        return ""
    text = _CTRL_RE.sub(" ", _HTML_RE.sub(" ", str(value)))
    return _WS_RE.sub(" ", text).strip()


def find_affirmative(text: str, terms: Tuple[str, ...] | List[str]) -> List[str]:
    """Return terms in `text` not immediately preceded by a negation word."""
    low = text.lower()
    return [
        t for t in sorted(terms, key=len, reverse=True)
        if any(not _NEG_RE.search(low[max(0, m.start() - 32):m.start()])
               for m in re.finditer(r"\b" + re.escape(t) + r"\b", low))
    ]


def _clamp_num(value: Any, lo: float, hi: float, as_int: bool = False) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    if not (lo <= num <= hi):
        return None
    return int(round(num)) if as_int else round(num, 1)


def clean_patient_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Clean a structured patient intake dict (delegates to data_service.cleaner if present)."""
    base = _repo_clean(raw) if _repo_clean is not None else dict(raw)
    complaint = clean_text(base.get("chief_complaint") or base.get("symptoms") or base.get("symptom"))
    raw_gender = clean_text(base.get("gender")).lower()
    temp = base.get("temperature_c") if base.get("temperature_c") is not None else base.get("temperature")

    return {
        "patient_id": clean_text(base.get("patient_id")) or "UNKNOWN",
        "age": _clamp_num(base.get("age"), 0, 120, as_int=True),
        "gender": _GENDER_MAP.get(raw_gender, "Unknown"),
        "temperature": _clamp_num(temp, 32.0, 44.0),
        "heart_rate": _clamp_num(base.get("heart_rate"), 30, 250, as_int=True),
        "systolic_bp": _clamp_num(base.get("systolic_bp"), 50, 260, as_int=True),
        "diastolic_bp": _clamp_num(base.get("diastolic_bp"), 30, 160, as_int=True),
        "spo2": _clamp_num(base.get("spo2"), 50, 100, as_int=True),
        "respiratory_rate": _clamp_num(base.get("respiratory_rate"), 6, 60, as_int=True),
        "pain_level": _clamp_num(base.get("pain_level"), 0, 10, as_int=True),
        "chronic_condition": 1 if str(base.get("chronic_condition", 0)).strip().lower() in ("1", "true", "yes") else 0,
        "symptoms_text": complaint,
    }


def to_model_features(
    text: str,
    red_flags: List[str],
    matched: List[str],
    severity: Optional[int],
    record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the exact 11-key dict expected by `ml_service.predict.get_prediction`."""
    cleaned = clean_text(text)
    f = dict(DEFAULTS)

    if (m := re.search(r"\b(\d{1,3})\s*(?:-?year-?old|yo)\b", cleaned, re.I)):
        f["age"] = min(120, int(m.group(1)))
    if re.search(r"\b(?:male|man)\b", cleaned, re.I):
        f["gender"] = "Male"
    elif re.search(r"\b(?:female|woman)\b", cleaned, re.I):
        f["gender"] = "Female"
    if (m := re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*°?f\b", cleaned, re.I)):
        f["temperature"] = round((float(m.group(1)) - 32) * 5 / 9, 1)
    elif find_affirmative(cleaned, ("high fever",)):
        f["temperature"] = 39.2
    elif find_affirmative(cleaned, ("fever",)):
        f["temperature"] = 38.2
    for pat, key in ((r"\bhr\s*(\d{2,3})\b", "heart_rate"), (r"\bspo2\s*(\d{2,3})%?\b", "spo2"), (r"\brr\s*(\d{1,2})\b", "respiratory_rate")):
        if (m := re.search(pat, cleaned, re.I)):
            f[key] = int(m.group(1))
    if (m := re.search(r"\bbp\s*(\d{2,3})/(\d{2,3})\b", cleaned, re.I)):
        f["systolic_bp"], f["diastolic_bp"] = int(m.group(1)), int(m.group(2))
    f["pain_level"] = min(10, int(m.group(1))) if (m := re.search(r"\bpain\s*(\d{1,2})(?:/10)?\b", cleaned, re.I)) else (8 if red_flags else min(10, severity or 2))
    if find_affirmative(cleaned, _CHRONIC):
        f["chronic_condition"] = 1

    joined = " ".join(red_flags + matched).lower()
    f["symptom"] = next((lbl for k, lbl in _SYM_MAP if k in joined), (red_flags or matched or ["General"])[0].title())

    # Structured cleaned record fields take precedence over text regexes.
    if record:
        for k in MODEL_FEATURES:
            if k in record and record[k] is not None:
                if k == "gender" and record[k] == "Unknown":
                    continue
                f[k] = record[k]
    return {k: f[k] for k in MODEL_FEATURES}
