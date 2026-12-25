"""Model engine adapter matching `ml_service.predict.get_prediction`.

Uses the team's real `ml_service.predict.get_prediction` when importable,
otherwise falls back to a contract-identical standalone mock.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

from agent_logic.data_adapter import CAT_KEYS, MODEL_FEATURES, NUM_KEYS

try:
    from ml_service.predict import get_prediction as _repo_predict  # type: ignore
except ImportError:
    _repo_predict = None

RESP_KEYS: Tuple[str, ...] = (
    "status", "prediction", "urgency", "confidence",
    "urgent_probability", "requires_manual_review", "error",
)

MODEL_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "call_model_engine",
    "description": "Calls ml_service.predict.get_prediction with 11 clinical features.",
    "parameters": {
        "type": "object",
        "required": ["features"],
        "properties": {"features": {"type": "object", "required": list(MODEL_FEATURES)}},
    },
}


def fallback_response(error: str) -> Dict[str, Any]:
    return {
        "status": "fallback", "prediction": None, "urgency": "unknown",
        "confidence": None, "urgent_probability": None,
        "requires_manual_review": True, "error": error,
    }


def _is_prob(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val) and 0.0 <= float(val) <= 1.0


def mock_predict(f: Dict[str, Any]) -> Dict[str, Any]:
    """Contract-identical mock of `ml_service.predict.get_prediction`."""
    if not isinstance(f, dict) or set(f) != set(MODEL_FEATURES):
        return fallback_response("Exact 11 required features needed")
    if any(isinstance(f[k], bool) or not isinstance(f[k], (int, float)) or not math.isfinite(f[k]) for k in NUM_KEYS):
        return fallback_response("Numerical features must be finite numbers")
    if any(not isinstance(f[k], str) or not f[k].strip() for k in CAT_KEYS):
        return fallback_response("Categorical features must be non-empty strings")

    z = (
        0.04 * (f["age"] - 50) + 0.06 * (f["heart_rate"] - 95)
        - 0.22 * (f["spo2"] - 94) + 0.35 * (f["pain_level"] - 4)
        + 0.60 * max(0.0, f["temperature"] - 37.8) + 0.50 * f["chronic_condition"]
        + (2.2 if f["symptom"].lower() in ("chest pain", "breathing difficulty", "severe bleeding") else 0.0)
    )
    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
    pred = int(prob >= 0.5)
    return {
        "status": "success", "prediction": pred,
        "urgency": "urgent" if pred else "non_urgent",
        "confidence": round(prob if pred else 1.0 - prob, 4),
        "urgent_probability": round(prob, 4),
        "requires_manual_review": True, "error": None,
    }


def predict(features: Dict[str, Any]) -> Dict[str, Any]:
    """Invoke live `ml_service.predict.get_prediction` if present, else mock."""
    return _repo_predict(features) if _repo_predict is not None else mock_predict(features)


def validate_response(resp: Any) -> Tuple[bool, Optional[str]]:
    if not isinstance(resp, dict) or not all(k in resp for k in RESP_KEYS):
        return False, "Missing required response keys"
    if resp["status"] == "fallback":
        return True, None
    if resp["status"] != "success":
        return False, f"Invalid status: {resp['status']!r}"
    pred = resp["prediction"]
    if isinstance(pred, bool) or pred not in (0, 1) or resp["urgency"] != ("urgent" if pred else "non_urgent"):
        return False, "Invalid or mismatched prediction/urgency"
    if not (_is_prob(resp["confidence"]) and _is_prob(resp["urgent_probability"]) and isinstance(resp["requires_manual_review"], bool)):
        return False, "Invalid probabilities or manual review flag"
    return True, None


def call_model_engine_tool(
    features: Dict[str, Any],
    model_fn: Callable[[Dict[str, Any]], Dict[str, Any]] = predict,
) -> Dict[str, Any]:
    """Schema-check input, call `model_fn`, and validate the 7-key output."""
    if not isinstance(features, dict) or set(features) != set(MODEL_FEATURES):
        return {"status": "ERROR", "error": "Features do not match MODEL_TOOL_SCHEMA"}
    try:
        raw = model_fn(features)
    except Exception as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    ok, err = validate_response(raw)
    if not ok:
        return {"status": "ERROR", "error": err}
    if raw["status"] == "fallback":
        return {"status": "FALLBACK", "error": raw.get("error") or "Model fallback"}
    return {"status": "OK", **{k: raw[k] for k in ("prediction", "urgency", "confidence", "urgent_probability", "requires_manual_review")}}
