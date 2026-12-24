"""Arogya Mitra Triage System — ReAct Agent with model_engine Tool (Ticket 2).

Sahyadri Regional Hospital Network | Team-gamma | Agentic AI Orchestrator

Connects the ReAct (Think -> Act -> Observe) triage loop to the team's
`ml_service.predict.get_prediction` contract (11 strictly validated input
features, 7-key structured JSON response):
- Input features (exact match with ml_service/train.py):
    Numerical: age, temperature, heart_rate, systolic_bp, diastolic_bp,
               spo2, respiratory_rate, pain_level, chronic_condition
    Categorical: gender, symptom
- Output contract (exact match with ml_service/predict.py):
    status, prediction, urgency, confidence, urgent_probability,
    requires_manual_review, error

When running inside the full repository with `ml_service` available, it uses
`ml_service.predict.get_prediction`. When running standalone (e.g., browser
runner with only `main.py`), it falls back to a contract-identical mock.
Pass any custom callable via `TriageAgent(model_fn=...)` for testing.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from ml_service.predict import get_prediction as _repo_get_prediction
except ImportError:
    _repo_get_prediction = None


# ---------------------------------------------------------------------------
# Constants aligned with ml_service/train.py & ml_service/predict.py
# ---------------------------------------------------------------------------

NUMERICAL_FEATURES: Tuple[str, ...] = (
    "age",
    "temperature",
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "spo2",
    "respiratory_rate",
    "pain_level",
    "chronic_condition",
)

CATEGORICAL_FEATURES: Tuple[str, ...] = (
    "gender",
    "symptom",
)

MODEL_FEATURES: Tuple[str, ...] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

REQUIRED_RESPONSE_KEYS: Tuple[str, ...] = (
    "status",
    "prediction",
    "urgency",
    "confidence",
    "urgent_probability",
    "requires_manual_review",
    "error",
)

# Neutral baseline defaults used only when a value is absent from intake text.
DEFAULT_VITALS: Dict[str, Any] = {
    "age": 40,
    "temperature": 37.0,
    "heart_rate": 80,
    "systolic_bp": 120,
    "diastolic_bp": 80,
    "spo2": 98,
    "respiratory_rate": 16,
    "pain_level": 2,
    "chronic_condition": 0,
    "gender": "Unknown",
    "symptom": "General",
}

NEGATION_LOOKBACK_CHARS = 32

RED_FLAG_KEYWORDS: Dict[str, str] = {
    "chest pain": "Possible acute coronary syndrome",
    "shortness of breath": "Possible acute respiratory distress",
    "difficulty breathing": "Possible acute respiratory distress",
    "unconscious": "Altered level of consciousness",
    "unresponsive": "Altered level of consciousness",
    "slurred speech": "Possible acute stroke",
    "facial droop": "Possible acute stroke",
    "stroke": "Possible acute stroke",
    "severe bleeding": "Acute hemorrhagic risk",
    "seizure": "Acute neurological emergency",
    "anaphylaxis": "Severe allergic reaction",
    "swelling of throat": "Potential airway compromise",
    "cyanosis": "Severe hypoxia",
    "confusion": "Acute altered mental status",
    "fainting": "Syncope with potential cardiac/neuro risk",
}

SEVERITY_SCORES: Dict[str, int] = {
    "high fever": 3,
    "103f": 3,
    "104f": 4,
    "persistent vomiting": 3,
    "blood in stool": 4,
    "severe abdominal pain": 4,
    "fracture": 3,
    "wheezing": 3,
    "dehydration": 3,
    "chest tightness": 3,
    "fever": 2,
    "abdominal pain": 2,
    "vomiting": 2,
    "dizziness": 2,
    "migraine": 2,
    "ear pain": 2,
    "sprain": 2,
    "rash": 1,
    "diarrhea": 2,
    "nausea": 1,
    "mild cough": 1,
    "cough": 1,
    "sore throat": 1,
    "runny nose": 1,
    "sneezing": 1,
    "mild headache": 1,
    "headache": 1,
    "fatigue": 1,
    "tired": 1,
    "cold": 1,
    "follow-up": 0,
    "routine check": 0,
}

# Maps raw phrases to the symptom labels seen in ml_service/generate_synthetic.py.
SYMPTOM_LABEL_MAP: List[Tuple[str, str]] = [
    ("chest pain", "Chest Pain"),
    ("chest tightness", "Chest Pain"),
    ("shortness of breath", "Breathing Difficulty"),
    ("difficulty breathing", "Breathing Difficulty"),
    ("wheezing", "Breathing Difficulty"),
    ("severe abdominal pain", "Abdominal Pain"),
    ("abdominal pain", "Abdominal Pain"),
    ("high fever", "Fever"),
    ("fever", "Fever"),
    ("migraine", "Headache"),
    ("mild headache", "Headache"),
    ("headache", "Headache"),
    ("mild cough", "Cough"),
    ("cough", "Cough"),
]

CHRONIC_CONDITION_TERMS: List[str] = [
    "diabetes",
    "hypertension",
    "high blood pressure",
    "asthma",
    "copd",
    "heart disease",
    "kidney disease",
    "chronic",
]

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|denies|denied|without|negative for|free of)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

AGE_PATTERN = re.compile(
    r"\b(\d{1,3})\s*(?:-?\s*year\s*-?\s*old|yo|y/o)\b",
    re.IGNORECASE,
)
TEMP_F_PATTERN = re.compile(r"\b(\d{2,3}(?:\.\d+)?)\s*°?\s*f\b", re.IGNORECASE)
TEMP_C_PATTERN = re.compile(r"\b(?:temp(?:erature)?\s*[:=]?\s*)(\d{2}(?:\.\d+)?)\s*°?\s*c?\b", re.IGNORECASE)
HR_PATTERN = re.compile(r"\b(?:hr|heart\s*rate|pulse)\s*[:=]?\s*(\d{2,3})\b", re.IGNORECASE)
BP_PATTERN = re.compile(r"\b(?:bp|blood\s*pressure)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b", re.IGNORECASE)
SPO2_PATTERN = re.compile(r"\b(?:spo2|o2\s*sat|oxygen)\s*[:=]?\s*(\d{2,3})\s*%?\b", re.IGNORECASE)
RR_PATTERN = re.compile(r"\b(?:rr|resp(?:iratory)?\s*rate)\s*[:=]?\s*(\d{1,2})\b", re.IGNORECASE)
PAIN_PATTERN = re.compile(r"\bpain(?:\s*level|\s*score)?\s*[:=]?\s*(\d{1,2})(?:\s*/\s*10)?\b", re.IGNORECASE)

SEX_PATTERNS: Dict[str, re.Pattern[str]] = {
    "Male": re.compile(r"\b(?:male|man|boy)\b", re.IGNORECASE),
    "Female": re.compile(r"\b(?:female|woman|girl)\b", re.IGNORECASE),
}

URGENCY_PROFILES: Dict[str, Dict[str, str]] = {
    "CRITICAL": {
        "department": "Emergency Resuscitation Bay",
        "recommendation": "Immediate physician assessment and continuous monitoring.",
    },
    "HIGH": {
        "department": "Urgent Outpatient / Emergency Fast-Track",
        "recommendation": "Prioritize nurse vitals and doctor consultation within 15-30 minutes.",
    },
    "MODERATE": {
        "department": "Priority Outpatient Department (OPD)",
        "recommendation": "Queue for outpatient consultation within 1-2 hours; recheck vitals if worsening.",
    },
    "LOW": {
        "department": "Routine Outpatient Department (OPD)",
        "recommendation": "Standard outpatient queue or supportive care advice.",
    },
    "NEEDS_INFO": {
        "department": "Triage Intake Desk",
        "recommendation": "Collect complete patient symptoms and baseline vitals before assigning urgency.",
    },
}


# ---------------------------------------------------------------------------
# Tool definition schema (interface advertised to the agent)
# ---------------------------------------------------------------------------

MODEL_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "call_model_engine",
    "description": (
        "Calls ml_service.predict.get_prediction(features_dict) with the exact "
        "11 clinical features required by the Arogya Mitra ensemble model and "
        "returns a validated urgency prediction, confidence, and urgent probability."
    ),
    "parameters": {
        "type": "object",
        "required": ["features"],
        "properties": {
            "features": {
                "type": "object",
                "description": "Exact 11-key feature dictionary for model_engine.",
                "required": list(MODEL_FEATURES),
                "additionalProperties": False,
            }
        },
    },
}


# ---------------------------------------------------------------------------
# Text helpers & exact 11-feature formatter
# ---------------------------------------------------------------------------


def _find_affirmative_matches(text: str, terms: List[str]) -> List[str]:
    """Return terms present in `text` that are not immediately negated."""
    lowered = text.lower()
    matched: List[str] = []
    seen_spans: List[Tuple[int, int]] = []

    for term in sorted(terms, key=len, reverse=True):
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for match in pattern.finditer(lowered):
            start, end = match.span()
            if any(s <= start and end <= e for s, e in seen_spans):
                continue
            prefix = lowered[max(0, start - NEGATION_LOOKBACK_CHARS) : start]
            if NEGATION_PATTERN.search(prefix):
                continue
            matched.append(term)
            seen_spans.append((start, end))
            break
    return matched


def _select_primary_symptom(
    symptoms_text: str,
    red_flags: List[str],
    matched_symptoms: List[str],
) -> str:
    """Pick the highest-priority normalized symptom label for the model."""
    present = set(item.lower() for item in red_flags + matched_symptoms)
    for phrase, label in SYMPTOM_LABEL_MAP:
        if phrase in present:
            return label

    for phrase, label in SYMPTOM_LABEL_MAP:
        if _find_affirmative_matches(symptoms_text, [phrase]):
            return label

    if red_flags:
        return red_flags[0].title()
    if matched_symptoms:
        return matched_symptoms[0].title()
    return DEFAULT_VITALS["symptom"]


def _extract_temperature_celsius(text: str) -> float:
    """Parse temperature in °F (converted to °C) or °C from text."""
    f_match = TEMP_F_PATTERN.search(text)
    if f_match:
        temp_f = float(f_match.group(1))
        if 90.0 <= temp_f <= 112.0:
            return round((temp_f - 32.0) * 5.0 / 9.0, 1)

    c_match = TEMP_C_PATTERN.search(text)
    if c_match:
        temp_c = float(c_match.group(1))
        if 32.0 <= temp_c <= 44.0:
            return round(temp_c, 1)

    if _find_affirmative_matches(text, ["high fever"]):
        return 39.2
    if _find_affirmative_matches(text, ["fever"]):
        return 38.2
    return float(DEFAULT_VITALS["temperature"])


def format_model_features(
    symptoms: str,
    red_flags: List[str],
    matched_symptoms: List[str],
    severity_score: Optional[int],
    vitals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the exact 11-key dict expected by `ml_service.predict.get_prediction`."""
    features: Dict[str, Any] = dict(DEFAULT_VITALS)

    age_match = AGE_PATTERN.search(symptoms)
    if age_match:
        age = int(age_match.group(1))
        if 0 <= age <= 120:
            features["age"] = age

    for label, pattern in SEX_PATTERNS.items():
        if pattern.search(symptoms):
            features["gender"] = label
            break

    features["temperature"] = _extract_temperature_celsius(symptoms)

    hr_match = HR_PATTERN.search(symptoms)
    if hr_match:
        features["heart_rate"] = int(hr_match.group(1))

    bp_match = BP_PATTERN.search(symptoms)
    if bp_match:
        features["systolic_bp"] = int(bp_match.group(1))
        features["diastolic_bp"] = int(bp_match.group(2))

    spo2_match = SPO2_PATTERN.search(symptoms)
    if spo2_match:
        features["spo2"] = int(spo2_match.group(1))

    rr_match = RR_PATTERN.search(symptoms)
    if rr_match:
        features["respiratory_rate"] = int(rr_match.group(1))

    pain_match = PAIN_PATTERN.search(symptoms)
    if pain_match:
        features["pain_level"] = min(10, max(0, int(pain_match.group(1))))
    elif red_flags:
        features["pain_level"] = 8
    elif severity_score is not None:
        features["pain_level"] = min(10, max(0, int(severity_score)))

    if _find_affirmative_matches(symptoms, CHRONIC_CONDITION_TERMS):
        features["chronic_condition"] = 1

    features["symptom"] = _select_primary_symptom(symptoms, red_flags, matched_symptoms)

    # Apply explicit structured vitals from an intake form if supplied.
    if vitals:
        for key in MODEL_FEATURES:
            if key in vitals and vitals[key] is not None:
                features[key] = vitals[key]

    return {key: features[key] for key in MODEL_FEATURES}


# ---------------------------------------------------------------------------
# model_engine integration (ml_service.predict contract + standalone mock)
# ---------------------------------------------------------------------------


def _mock_fallback(error: str) -> Dict[str, Any]:
    """Match `ml_service.predict.fallback_response` shape exactly."""
    return {
        "status": "fallback",
        "prediction": None,
        "urgency": "unknown",
        "confidence": None,
        "urgent_probability": None,
        "requires_manual_review": True,
        "error": error,
    }


def mock_get_prediction(features_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Standalone mock matching `ml_service.predict.get_prediction` contract.

    Used only when `ml_service.predict` is not importable (e.g., running
    `main.py` alone in the browser editor).
    """
    if not isinstance(features_dict, dict):
        return _mock_fallback("Input must be a dictionary")

    missing = [key for key in MODEL_FEATURES if key not in features_dict]
    if missing:
        return _mock_fallback("Missing required features: " + ", ".join(missing))

    unexpected = [key for key in features_dict if key not in MODEL_FEATURES]
    if unexpected:
        return _mock_fallback("Unexpected features: " + ", ".join(map(str, unexpected)))

    for feature in NUMERICAL_FEATURES:
        val = features_dict[feature]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return _mock_fallback(f"{feature} must be numerical")
        if not math.isfinite(val):
            return _mock_fallback(f"{feature} must be finite")

    for feature in CATEGORICAL_FEATURES:
        val = features_dict[feature]
        if not isinstance(val, str) or not val.strip():
            return _mock_fallback(f"{feature} must be a non-empty string")

    # Mirror the signal weights used in ml_service/generate_synthetic.py.
    age = float(features_dict["age"])
    hr = float(features_dict["heart_rate"])
    spo2 = float(features_dict["spo2"])
    pain = float(features_dict["pain_level"])
    temp = float(features_dict["temperature"])
    rr = float(features_dict["respiratory_rate"])
    chronic = int(features_dict["chronic_condition"])
    symptom = features_dict["symptom"].lower()

    logit = (
        0.04 * (age - 50.0)
        + 0.06 * (hr - 95.0)
        - 0.22 * (spo2 - 94.0)
        + 0.35 * (pain - 4.0)
        + 0.60 * max(0.0, temp - 37.8)
        + 0.12 * max(0.0, rr - 20.0)
        + 0.50 * chronic
    )
    if symptom in ("chest pain", "breathing difficulty", "severe bleeding", "stroke", "seizure"):
        logit += 2.2

    urgent_probability = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
    prediction = 1 if urgent_probability >= 0.5 else 0
    urgency = "urgent" if prediction == 1 else "non_urgent"
    confidence = urgent_probability if prediction == 1 else (1.0 - urgent_probability)

    return {
        "status": "success",
        "prediction": prediction,
        "urgency": urgency,
        "confidence": round(confidence, 4),
        "urgent_probability": round(urgent_probability, 4),
        "requires_manual_review": True,
        "error": None,
    }


def model_engine(features_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Invoke the repo's `ml_service.predict.get_prediction` if present, else mock."""
    if _repo_get_prediction is not None:
        return _repo_get_prediction(features_dict)
    return mock_get_prediction(features_dict)


def _is_valid_probability(value: Any) -> bool:
    """Return True if `value` is a finite int/float (not bool) in [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and 0.0 <= float(value) <= 1.0


def validate_model_response(response: Any) -> Tuple[bool, Optional[str]]:
    """Validate a response against `ml_service.predict.get_prediction`'s contract."""
    if not isinstance(response, dict):
        return False, f"Expected dict response from model_engine, got {type(response).__name__}."

    missing = [key for key in REQUIRED_RESPONSE_KEYS if key not in response]
    if missing:
        return False, f"Missing required response field(s): {', '.join(missing)}."

    status = response["status"]
    if status == "fallback":
        return True, None
    if status != "success":
        return False, f"Unexpected 'status' ({status!r}); expected 'success' or 'fallback'."

    pred = response["prediction"]
    if isinstance(pred, bool) or pred not in (0, 1):
        return False, f"Invalid 'prediction' ({pred!r}); expected 0 or 1."

    urgency = response["urgency"]
    expected_urgency = "urgent" if pred == 1 else "non_urgent"
    if urgency != expected_urgency:
        return (
            False,
            f"Inconsistent 'urgency' ({urgency!r}) for prediction={pred}; expected {expected_urgency!r}.",
        )

    if not _is_valid_probability(response["confidence"]):
        return False, f"Invalid 'confidence' ({response['confidence']!r}); expected number in [0.0, 1.0]."

    if not _is_valid_probability(response["urgent_probability"]):
        return (
            False,
            f"Invalid 'urgent_probability' ({response['urgent_probability']!r}); expected number in [0.0, 1.0].",
        )

    if not isinstance(response["requires_manual_review"], bool):
        return False, "Field 'requires_manual_review' must be a boolean."

    return True, None


# ---------------------------------------------------------------------------
# Agent tools
# ---------------------------------------------------------------------------


def assess_vital_red_flags(symptoms: str) -> Dict[str, Any]:
    """Screen raw symptom text for life-threatening red flags."""
    detected_terms = _find_affirmative_matches(symptoms, list(RED_FLAG_KEYWORDS.keys()))
    reasons = [RED_FLAG_KEYWORDS[term] for term in detected_terms]
    return {
        "tool": "assess_vital_red_flags",
        "red_flags": detected_terms,
        "clinical_concerns": sorted(set(reasons)),
        "immediate_risk": len(detected_terms) > 0,
    }


def score_symptom_severity(symptoms: str) -> Dict[str, Any]:
    """Compute a symptom severity score (0-10) for non-critical cases."""
    matched_terms = _find_affirmative_matches(symptoms, list(SEVERITY_SCORES.keys()))
    raw_score = sum(SEVERITY_SCORES[term] for term in matched_terms)
    return {
        "tool": "score_symptom_severity",
        "matched_symptoms": matched_terms,
        "severity_score": min(10, raw_score),
        "scale": "0-10",
    }


def rule_based_fallback_classification(
    red_flags: List[str],
    severity_score: Optional[int],
    symptoms_provided: bool,
) -> Dict[str, Any]:
    """Safe rule-based triage used when intake is empty or model_engine fails."""
    if not symptoms_provided:
        urgency_level = "NEEDS_INFO"
        urgency_score = 0.0
    elif red_flags:
        urgency_level = "CRITICAL"
        urgency_score = 0.95
    else:
        score = severity_score if severity_score is not None else 0
        if score >= 6:
            urgency_level = "HIGH"
            urgency_score = round(min(0.89, 0.70 + (score - 6) * 0.04), 2)
        elif score >= 3:
            urgency_level = "MODERATE"
            urgency_score = round(0.45 + (score - 3) * 0.08, 2)
        else:
            urgency_level = "LOW"
            urgency_score = round(0.15 + score * 0.08, 2)

    profile = URGENCY_PROFILES[urgency_level]
    return {
        "urgency_level": urgency_level,
        "urgency_score": urgency_score,
        "department": profile["department"],
        "recommendation": profile["recommendation"],
    }


def interpret_model_prediction(
    model_response: Dict[str, Any],
    immediate_risk: bool,
    severity_score: Optional[int],
) -> Tuple[Dict[str, Any], bool]:
    """Translate binary model output into a hospital triage tier and safety flag."""
    urgent_prob = round(float(model_response["urgent_probability"]), 4)
    prediction = int(model_response["prediction"])
    requires_review = bool(model_response["requires_manual_review"])

    if immediate_risk:
        urgency_level = "CRITICAL"
        urgency_score = max(0.95, urgent_prob)
        if prediction == 0:
            requires_review = True
    elif prediction == 1:
        urgency_level = "HIGH" if urgent_prob >= 0.70 else "MODERATE"
        urgency_score = urgent_prob
    else:
        if severity_score is not None and severity_score >= 3:
            urgency_level = "MODERATE"
        else:
            urgency_level = "LOW"
        urgency_score = urgent_prob

    profile = URGENCY_PROFILES[urgency_level]
    return (
        {
            "urgency_level": urgency_level,
            "urgency_score": round(urgency_score, 4),
            "department": profile["department"],
            "recommendation": profile["recommendation"],
        },
        requires_review,
    )


def call_model_engine_tool(
    features: Dict[str, Any],
    model_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """Tool wrapper: safely invoke `model_fn` and validate its response."""
    try:
        raw_response = model_fn(features)
    except Exception as exc:
        return {
            "tool": "call_model_engine",
            "status": "ERROR",
            "error": f"model_engine raised {type(exc).__name__}: {exc}",
        }

    is_valid, error_message = validate_model_response(raw_response)
    if not is_valid:
        return {
            "tool": "call_model_engine",
            "status": "ERROR",
            "error": error_message,
            "raw_response": repr(raw_response),
        }

    if raw_response["status"] == "fallback":
        return {
            "tool": "call_model_engine",
            "status": "FALLBACK",
            "error": raw_response.get("error") or "model_engine returned fallback status",
            "requires_manual_review": True,
        }

    return {
        "tool": "call_model_engine",
        "status": "OK",
        "prediction": int(raw_response["prediction"]),
        "urgency": raw_response["urgency"],
        "confidence": round(float(raw_response["confidence"]), 4),
        "urgent_probability": round(float(raw_response["urgent_probability"]), 4),
        "requires_manual_review": bool(raw_response["requires_manual_review"]),
    }


def finalize_triage(
    urgency_level: str,
    urgency_score: float,
    department: str,
    recommendation: str,
    rationale: str,
    model_status: str,
    model_confidence: Optional[float] = None,
    requires_manual_review: bool = True,
) -> Dict[str, Any]:
    """Terminal tool: record the final triage decision and stop the agent loop."""
    return {
        "tool": "finalize_triage",
        "status": "FINALIZED",
        "urgency_level": urgency_level,
        "urgency_score": urgency_score,
        "department": department,
        "recommendation": recommendation,
        "rationale": rationale,
        "model_status": model_status,
        "model_confidence": model_confidence,
        "requires_manual_review": requires_manual_review,
    }


# ---------------------------------------------------------------------------
# ReAct Agent state and implementation
# ---------------------------------------------------------------------------


@dataclass
class AgentStep:
    """Single Thought -> Action -> Observation record."""

    step: int
    thought: str
    action: str
    action_input: Dict[str, Any]
    observation: Dict[str, Any]


@dataclass
class TriageState:
    """Mutable working memory tracked across ReAct iterations."""

    patient_description: str
    symptoms_provided: bool
    vitals: Optional[Dict[str, Any]] = None
    red_flags_checked: bool = False
    red_flags: List[str] = field(default_factory=list)
    clinical_concerns: List[str] = field(default_factory=list)
    immediate_risk: bool = False
    severity_checked: bool = False
    severity_score: Optional[int] = None
    matched_symptoms: List[str] = field(default_factory=list)
    model_called: bool = False
    model_features: Optional[Dict[str, Any]] = None
    model_output: Optional[Dict[str, Any]] = None
    model_error: Optional[str] = None
    classification: Optional[Dict[str, Any]] = None
    model_status: str = "not_used"
    requires_manual_review: bool = True
    urgency_determined: bool = False
    final_decision: Optional[Dict[str, Any]] = None


class TriageAgent:
    """ReAct orchestrator that invokes `model_engine` as a structured tool."""

    def __init__(
        self,
        max_steps: int = 5,
        verbose: bool = True,
        model_fn: Callable[[Dict[str, Any]], Dict[str, Any]] = model_engine,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.max_steps = max_steps
        self.verbose = verbose
        self.model_fn = model_fn
        self.tool_schemas: List[Dict[str, Any]] = [MODEL_TOOL_SCHEMA]
        self.tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "assess_vital_red_flags": assess_vital_red_flags,
            "score_symptom_severity": score_symptom_severity,
            "call_model_engine": lambda features: call_model_engine_tool(
                features=features, model_fn=self.model_fn
            ),
            "finalize_triage": finalize_triage,
        }

    def think(self, state: TriageState) -> Tuple[str, str, Dict[str, Any]]:
        """Reason about clinical risk and select the next tool to invoke."""
        if not state.symptoms_provided:
            fallback = rule_based_fallback_classification([], None, symptoms_provided=False)
            state.classification = fallback
            state.model_status = "skipped_empty_input"
            state.requires_manual_review = True
            return (
                "No symptom description was provided, so calling model_engine would not "
                "produce a reliable prediction. Finalizing as NEEDS_INFO for nurse intake.",
                "finalize_triage",
                {
                    "urgency_level": fallback["urgency_level"],
                    "urgency_score": fallback["urgency_score"],
                    "department": fallback["department"],
                    "recommendation": fallback["recommendation"],
                    "rationale": "Empty symptom description; baseline intake required.",
                    "model_status": state.model_status,
                    "requires_manual_review": True,
                },
            )

        if not state.red_flags_checked:
            return (
                "First, I need to screen the patient description for critical red-flag "
                "symptoms before formatting the 11 features for model_engine.",
                "assess_vital_red_flags",
                {"symptoms": state.patient_description},
            )

        if not state.immediate_risk and not state.severity_checked:
            return (
                "No immediate red flags were found. Next, I will score symptom severity "
                "to enrich the structured features passed to model_engine.",
                "score_symptom_severity",
                {"symptoms": state.patient_description},
            )

        if not state.model_called:
            features = format_model_features(
                symptoms=state.patient_description,
                red_flags=state.red_flags,
                matched_symptoms=state.matched_symptoms,
                severity_score=state.severity_score,
                vitals=state.vitals,
            )
            if state.immediate_risk:
                thought = (
                    f"Red flags detected ({', '.join(state.red_flags)}). Bypassing routine "
                    "severity scoring and invoking model_engine directly with the formatted "
                    "11-feature payload."
                )
            else:
                thought = (
                    f"Severity score is {state.severity_score}/10. Passing the formatted "
                    "11-feature payload to model_engine for a data-driven urgency prediction."
                )
            return (thought, "call_model_engine", {"features": features})

        cls = state.classification or rule_based_fallback_classification(
            state.red_flags, state.severity_score, symptoms_provided=True
        )
        confidence = state.model_output.get("confidence") if state.model_output else None
        rationale = self._build_rationale(state, cls)

        if state.model_status == "ok" and state.model_output is not None:
            thought = (
                f"model_engine returned urgency='{state.model_output['urgency']}' "
                f"(urgent_probability={state.model_output['urgent_probability']}, "
                f"confidence={confidence}). Interpreted final urgency as "
                f"{cls['urgency_level']}; finalizing triage."
            )
        else:
            thought = (
                f"model_engine could not return a valid prediction ({state.model_error}). "
                f"Applying rule-based clinical fallback ({cls['urgency_level']}) and "
                "flagging for manual nurse review."
            )

        return (
            thought,
            "finalize_triage",
            {
                "urgency_level": cls["urgency_level"],
                "urgency_score": cls["urgency_score"],
                "department": cls["department"],
                "recommendation": cls["recommendation"],
                "rationale": rationale,
                "model_status": state.model_status,
                "model_confidence": confidence,
                "requires_manual_review": state.requires_manual_review,
            },
        )

    def _build_rationale(self, state: TriageState, classification: Dict[str, Any]) -> str:
        """Build a nurse-readable rationale combining model output and clinical rules."""
        parts: List[str] = []

        if state.model_status == "ok" and state.model_output is not None:
            parts.append(
                f"model_engine predicted '{state.model_output['urgency']}' "
                f"(prediction={state.model_output['prediction']}, "
                f"urgent_probability={state.model_output['urgent_probability']}, "
                f"confidence={state.model_output['confidence']})."
            )
        elif state.model_error:
            parts.append(
                f"model_engine unavailable/invalid ({state.model_error}); "
                "applied rule-based fallback and flagged for manual review."
            )

        if state.immediate_risk:
            parts.append(
                f"Red flags detected: {', '.join(state.red_flags)} "
                f"({'; '.join(state.clinical_concerns)})."
            )
            if state.model_status == "ok" and state.model_output["prediction"] == 0:
                parts.append(
                    "Clinical safety override applied: escalated to CRITICAL due to red flags."
                )
        elif state.matched_symptoms:
            parts.append(
                f"Severity score {state.severity_score}/10 from symptoms: "
                f"{', '.join(state.matched_symptoms)}."
            )

        if not parts:
            parts.append(f"Assigned {classification['urgency_level']} urgency based on intake rules.")

        return " ".join(parts)

    def act(self, action_name: str, action_input: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the chosen tool from the registry."""
        tool_fn = self.tools.get(action_name)
        if tool_fn is None:
            return {"status": "ERROR", "error": f"Unknown tool requested: {action_name}"}
        return tool_fn(**action_input)

    def observe(
        self,
        action_name: str,
        action_input: Dict[str, Any],
        observation: Dict[str, Any],
        state: TriageState,
    ) -> None:
        """Update working memory from the tool output and check the stop condition."""
        if action_name == "assess_vital_red_flags":
            state.red_flags_checked = True
            state.red_flags = observation.get("red_flags", [])
            state.clinical_concerns = observation.get("clinical_concerns", [])
            state.immediate_risk = bool(observation.get("immediate_risk", False))

        elif action_name == "score_symptom_severity":
            state.severity_checked = True
            state.severity_score = observation.get("severity_score", 0)
            state.matched_symptoms = observation.get("matched_symptoms", [])

        elif action_name == "call_model_engine":
            state.model_called = True
            state.model_features = action_input.get("features")

            if observation.get("status") == "OK":
                state.model_status = "ok"
                state.model_output = observation
                state.classification, state.requires_manual_review = interpret_model_prediction(
                    model_response=observation,
                    immediate_risk=state.immediate_risk,
                    severity_score=state.severity_score,
                )
            else:
                state.model_status = "fallback"
                state.model_error = observation.get("error", "Unknown model error")
                state.requires_manual_review = True
                state.classification = rule_based_fallback_classification(
                    red_flags=state.red_flags,
                    severity_score=state.severity_score,
                    symptoms_provided=state.symptoms_provided,
                )

        elif action_name == "finalize_triage":
            if observation.get("status") == "FINALIZED":
                state.urgency_determined = True
                state.final_decision = observation

    def _log_step(self, record: AgentStep) -> None:
        """Print a readable Thought/Action/Observation trace."""
        if not self.verbose:
            return
        print(f"--- Step {record.step}/{self.max_steps} ---")
        print(f"Thought: {record.thought}")
        print(f"Action: {record.action}({json.dumps(record.action_input)})")
        print(f"Observation: {json.dumps(record.observation)}")

    def run(
        self,
        patient_description: str,
        vitals: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run the Think -> Act -> Observe loop until urgency is finalized or max_steps."""
        cleaned = (patient_description or "").strip()
        state = TriageState(
            patient_description=cleaned,
            symptoms_provided=bool(cleaned),
            vitals=vitals,
        )
        history: List[AgentStep] = []

        if self.verbose:
            backend = "ml_service.predict.get_prediction" if (
                self.model_fn is model_engine and _repo_get_prediction is not None
            ) else getattr(self.model_fn, "__name__", "custom_model_fn")
            print("=" * 72)
            print(f"Arogya Mitra Triage Agent (backend: {backend})")
            print(f"Patient Description: {cleaned if cleaned else '<empty>'}")
            print(f"Max Steps: {self.max_steps}")
            print("=" * 72)

        step = 0
        while step < self.max_steps and not state.urgency_determined:
            step += 1
            thought, action_name, action_input = self.think(state)
            observation = self.act(action_name, action_input)
            self.observe(action_name, action_input, observation, state)

            record = AgentStep(
                step=step,
                thought=thought,
                action=action_name,
                action_input=action_input,
                observation=observation,
            )
            history.append(record)
            self._log_step(record)

        if state.urgency_determined and state.final_decision is not None:
            stop_reason = "urgency_determined"
            result = state.final_decision
        else:
            stop_reason = "max_steps_reached"
            result = {
                "status": "INCOMPLETE",
                "urgency_level": "NEEDS_REVIEW",
                "urgency_score": None,
                "department": "Triage Intake Desk",
                "recommendation": (
                    "Agent reached max_steps before finalizing urgency. "
                    "Escalate to a triage nurse for manual assessment."
                ),
                "rationale": f"Stopped after {step} step(s) due to max_steps limit.",
                "model_status": state.model_status,
                "model_confidence": None,
                "requires_manual_review": True,
            }

        if self.verbose:
            print("-" * 72)
            print(f"Stop Reason: {stop_reason} (steps used: {step}/{self.max_steps})")
            print(
                f"Final Urgency: {result['urgency_level']} "
                f"(score={result['urgency_score']}, model_status={result['model_status']})"
            )
            print(f"Department: {result['department']}")
            print(f"Recommendation: {result['recommendation']}")
            print(f"Rationale: {result['rationale']}")
            if result.get("requires_manual_review"):
                print("Flag: REQUIRES MANUAL REVIEW")
            print("=" * 72)
            print()

        return {
            "patient_description": cleaned,
            "steps_taken": step,
            "max_steps": self.max_steps,
            "stop_reason": stop_reason,
            "model_features": state.model_features,
            "decision": result,
            "history": [
                {
                    "step": item.step,
                    "thought": item.thought,
                    "action": item.action,
                    "action_input": item.action_input,
                    "observation": item.observation,
                }
                for item in history
            ],
        }


# ---------------------------------------------------------------------------
# Sample demonstration cases
# ---------------------------------------------------------------------------


def main() -> None:
    def invalid_response_model(_features: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "success",
            "prediction": 1,
            "urgency": "non_urgent",  # inconsistent with prediction=1
            "confidence": 1.4,        # out of range
            "urgent_probability": 0.9,
            "requires_manual_review": True,
            "error": None,
        }

    def missing_model_fallback(_features: Dict[str, Any]) -> Dict[str, Any]:
        return _mock_fallback("Trained model file not found")

    def crashing_model(_features: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("model_engine service timeout")

    cases = [
        {
            "label": "Case 1: Critical Red-Flag Patient with Vitals",
            "description": (
                "62-year-old male with crushing chest pain and shortness of breath, "
                "BP 95/60, HR 122, SpO2 89%, RR 26, pain 9/10, history of hypertension."
            ),
            "model_fn": model_engine,
        },
        {
            "label": "Case 2: High-Acuity Non-Red-Flag Patient",
            "description": (
                "38-year-old female with high fever of 103F, persistent vomiting, "
                "and dehydration, HR 108, pain 6/10."
            ),
            "model_fn": model_engine,
        },
        {
            "label": "Case 3: Mild Routine Patient (negation respected)",
            "description": (
                "25-year-old male with mild sore throat and runny nose for 2 days, "
                "no fever and no chest pain."
            ),
            "model_fn": model_engine,
        },
        {
            "label": "Case 4: Invalid Model Response (inconsistent prediction/urgency)",
            "description": "Patient reports moderate abdominal pain and nausea since morning.",
            "model_fn": invalid_response_model,
        },
        {
            "label": "Case 5: model_engine Fallback Status (missing triage_model.pkl)",
            "description": "55-year-old female with severe bleeding from forearm.",
            "model_fn": missing_model_fallback,
        },
        {
            "label": "Case 6: model_engine Runtime Exception (timeout)",
            "description": "45-year-old male with fever and persistent vomiting.",
            "model_fn": crashing_model,
        },
    ]

    for case in cases:
        print(f"### {case['label']}")
        agent = TriageAgent(max_steps=5, verbose=True, model_fn=case["model_fn"])
        agent.run(case["description"])


if __name__ == "__main__":
    main()
