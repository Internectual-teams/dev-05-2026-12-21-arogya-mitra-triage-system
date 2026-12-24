"""Arogya Mitra Triage System — ReAct Agent + model_engine Tool (Ticket 2).

Team-gamma | Agentic AI Orchestrator
Matches `ml_service/train.py` (11 exact features) and `ml_service/predict.py`
(7-key JSON response) when importable, else uses a contract-identical mock.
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

NUM_FEATURES = ("age", "temperature", "heart_rate", "systolic_bp", "diastolic_bp",
                "spo2", "respiratory_rate", "pain_level", "chronic_condition")
CAT_FEATURES = ("gender", "symptom")
MODEL_FEATURES = NUM_FEATURES + CAT_FEATURES
RESPONSE_KEYS = ("status", "prediction", "urgency", "confidence",
                 "urgent_probability", "requires_manual_review", "error")
DEFAULTS: Dict[str, Any] = {
    "age": 40, "temperature": 37.0, "heart_rate": 80, "systolic_bp": 120,
    "diastolic_bp": 80, "spo2": 98, "respiratory_rate": 16, "pain_level": 2,
    "chronic_condition": 0, "gender": "Unknown", "symptom": "General",
}

NEG_LOOKBACK = 32
NEG_RE = re.compile(r"\b(?:no|not|denies|without|negative for)\s+(?:\w+\s+){0,2}$", re.I)

RED_FLAGS = {
    "chest pain": "Possible ACS", "shortness of breath": "Respiratory distress",
    "difficulty breathing": "Respiratory distress", "unconscious": "Altered consciousness",
    "stroke": "Possible stroke", "slurred speech": "Possible stroke",
    "severe bleeding": "Hemorrhagic risk", "seizure": "Neurological emergency",
    "anaphylaxis": "Severe allergy", "fainting": "High-risk syncope",
}
SEVERITY = {
    "high fever": 3, "103f": 3, "104f": 4, "persistent vomiting": 3, "dehydration": 3,
    "severe abdominal pain": 4, "wheezing": 3, "fracture": 3, "fever": 2,
    "abdominal pain": 2, "vomiting": 2, "dizziness": 2, "diarrhea": 2, "nausea": 1,
    "cough": 1, "sore throat": 1, "runny nose": 1, "headache": 1, "fatigue": 1,
}
SYMPTOM_MAP = (
    ("chest pain", "Chest Pain"), ("shortness of breath", "Breathing Difficulty"),
    ("difficulty breathing", "Breathing Difficulty"), ("abdominal pain", "Abdominal Pain"),
    ("fever", "Fever"), ("headache", "Headache"), ("cough", "Cough"),
)
CHRONIC = ("diabetes", "hypertension", "asthma", "copd", "heart disease", "chronic")
PROFILES = {
    "CRITICAL": ("Emergency Resuscitation Bay", "Immediate physician assessment."),
    "HIGH": ("Urgent OPD / Fast-Track", "Doctor review within 15-30 min."),
    "MODERATE": ("Priority OPD", "Doctor review within 1-2 hours."),
    "LOW": ("Routine OPD", "Standard queue or supportive care."),
    "NEEDS_INFO": ("Triage Intake Desk", "Collect symptoms and vitals first."),
}

MODEL_TOOL_SCHEMA: Dict[str, Any] = {
    "name": "call_model_engine",
    "description": "Calls model_engine with 11 clinical features and returns urgency.",
    "parameters": {
        "type": "object", "required": ["features"],
        "properties": {"features": {"type": "object", "required": list(MODEL_FEATURES)}},
    },
}


def _find_matches(text: str, terms: List[str]) -> List[str]:
    """Return terms in `text` not immediately preceded by a negation."""
    low, out, spans = text.lower(), [], []
    for term in sorted(terms, key=len, reverse=True):
        for m in re.finditer(r"\b" + re.escape(term) + r"\b", low):
            s, e = m.span()
            if any(a <= s and e <= b for a, b in spans):
                continue
            if NEG_RE.search(low[max(0, s - NEG_LOOKBACK) : s]):
                continue
            out.append(term)
            spans.append((s, e))
            break
    return out


def format_model_features(
    text: str, red_flags: List[str], matched: List[str],
    severity: Optional[int], vitals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Format intake text into the exact 11-key dict for model_engine."""
    f = dict(DEFAULTS)
    if (m := re.search(r"\b(\d{1,3})\s*(?:-?\s*year\s*-?\s*old|yo|y/o)\b", text, re.I)):
        if int(m.group(1)) <= 120:
            f["age"] = int(m.group(1))
    if re.search(r"\b(?:male|man|boy)\b", text, re.I):
        f["gender"] = "Male"
    elif re.search(r"\b(?:female|woman|girl)\b", text, re.I):
        f["gender"] = "Female"

    if (m := re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*°?\s*f\b", text, re.I)):
        f["temperature"] = round((float(m.group(1)) - 32) * 5 / 9, 1)
    elif (m := re.search(r"\btemp(?:erature)?\s*[:=]?\s*(\d{2}(?:\.\d+)?)\s*°?\s*c?\b", text, re.I)):
        f["temperature"] = round(float(m.group(1)), 1)
    elif _find_matches(text, ["high fever"]):
        f["temperature"] = 39.2
    elif _find_matches(text, ["fever"]):
        f["temperature"] = 38.2

    for pat, key in (
        (r"\b(?:hr|heart\s*rate|pulse)\s*[:=]?\s*(\d{2,3})\b", "heart_rate"),
        (r"\b(?:spo2|o2\s*sat|oxygen)\s*[:=]?\s*(\d{2,3})\s*%?\b", "spo2"),
        (r"\b(?:rr|resp(?:iratory)?\s*rate)\s*[:=]?\s*(\d{1,2})\b", "respiratory_rate"),
    ):
        if (m := re.search(pat, text, re.I)):
            f[key] = int(m.group(1))
    if (m := re.search(r"\b(?:bp|blood\s*pressure)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b", text, re.I)):
        f["systolic_bp"], f["diastolic_bp"] = int(m.group(1)), int(m.group(2))
    if (m := re.search(r"\bpain(?:\s*level)?\s*[:=]?\s*(\d{1,2})(?:\s*/\s*10)?\b", text, re.I)):
        f["pain_level"] = min(10, max(0, int(m.group(1))))
    elif red_flags:
        f["pain_level"] = 8
    elif severity is not None:
        f["pain_level"] = min(10, max(0, int(severity)))
    if _find_matches(text, list(CHRONIC)):
        f["chronic_condition"] = 1

    joined = " ".join(red_flags + matched).lower()
    f["symptom"] = next((lbl for k, lbl in SYMPTOM_MAP if k in joined), None) or (
        red_flags[0].title() if red_flags else (matched[0].title() if matched else "General")
    )
    for k, v in (vitals or {}).items():
        if k in MODEL_FEATURES and v is not None:
            f[k] = v
    return {k: f[k] for k in MODEL_FEATURES}


def _fallback_resp(error: str) -> Dict[str, Any]:
    return {"status": "fallback", "prediction": None, "urgency": "unknown",
            "confidence": None, "urgent_probability": None,
            "requires_manual_review": True, "error": error}


def _is_prob(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and 0 <= float(v) <= 1


def mock_get_prediction(features: Dict[str, Any]) -> Dict[str, Any]:
    """Contract-identical mock of `ml_service.predict.get_prediction`."""
    if not isinstance(features, dict):
        return _fallback_resp("Input must be a dict")
    if (miss := [k for k in MODEL_FEATURES if k not in features]):
        return _fallback_resp(f"Missing: {', '.join(miss)}")
    if (extra := [k for k in features if k not in MODEL_FEATURES]):
        return _fallback_resp(f"Unexpected: {', '.join(map(str, extra))}")
    for k in NUM_FEATURES:
        v = features[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return _fallback_resp(f"{k} must be finite number")
    for k in CAT_FEATURES:
        if not isinstance(features[k], str) or not features[k].strip():
            return _fallback_resp(f"{k} must be non-empty str")

    logit = (
        0.04 * (features["age"] - 50) + 0.06 * (features["heart_rate"] - 95)
        - 0.22 * (features["spo2"] - 94) + 0.35 * (features["pain_level"] - 4)
        + 0.60 * max(0.0, features["temperature"] - 37.8)
        + 0.12 * max(0.0, features["respiratory_rate"] - 20)
        + 0.50 * int(features["chronic_condition"])
        + (2.2 if features["symptom"].lower() in ("chest pain", "breathing difficulty", "severe bleeding", "stroke", "seizure") else 0.0)
    )
    prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
    pred = int(prob >= 0.5)
    return {"status": "success", "prediction": pred, "urgency": "urgent" if pred else "non_urgent",
            "confidence": round(prob if pred else 1 - prob, 4), "urgent_probability": round(prob, 4),
            "requires_manual_review": True, "error": None}


def model_engine(features: Dict[str, Any]) -> Dict[str, Any]:
    return _repo_get_prediction(features) if _repo_get_prediction else mock_get_prediction(features)


def validate_model_response(resp: Any) -> Tuple[bool, Optional[str]]:
    if not isinstance(resp, dict):
        return False, f"Expected dict, got {type(resp).__name__}"
    if (miss := [k for k in RESPONSE_KEYS if k not in resp]):
        return False, f"Missing keys: {', '.join(miss)}"
    if resp["status"] == "fallback":
        return True, None
    if resp["status"] != "success":
        return False, f"Bad status: {resp['status']!r}"
    pred = resp["prediction"]
    if isinstance(pred, bool) or pred not in (0, 1):
        return False, f"Bad prediction: {pred!r}"
    if resp["urgency"] != ("urgent" if pred else "non_urgent"):
        return False, f"Urgency {resp['urgency']!r} != prediction {pred}"
    if not (_is_prob(resp["confidence"]) and _is_prob(resp["urgent_probability"])):
        return False, "Probabilities must be in [0, 1]"
    if not isinstance(resp["requires_manual_review"], bool):
        return False, "requires_manual_review must be bool"
    return True, None


def call_model_engine_tool(features: Dict[str, Any], model_fn: Callable) -> Dict[str, Any]:
    """Validate input against MODEL_TOOL_SCHEMA, call model_fn, validate output."""
    req = MODEL_TOOL_SCHEMA["parameters"]["properties"]["features"]["required"]
    if not isinstance(features, dict) or set(features) != set(req):
        return {"status": "ERROR", "error": "Features do not match MODEL_TOOL_SCHEMA"}
    try:
        raw = model_fn(features)
    except Exception as exc:
        return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    ok, err = validate_model_response(raw)
    if not ok:
        return {"status": "ERROR", "error": err}
    if raw["status"] == "fallback":
        return {"status": "FALLBACK", "error": raw.get("error") or "Model fallback"}
    return {"status": "OK", "prediction": int(raw["prediction"]), "urgency": raw["urgency"],
            "confidence": round(float(raw["confidence"]), 4),
            "urgent_probability": round(float(raw["urgent_probability"]), 4),
            "requires_manual_review": raw["requires_manual_review"]}


def rule_fallback(red_flags: List[str], severity: Optional[int], has_text: bool) -> Dict[str, Any]:
    if not has_text:
        lvl, score = "NEEDS_INFO", 0.0
    elif red_flags:
        lvl, score = "CRITICAL", 0.95
    else:
        s = severity or 0
        lvl, score = (("HIGH", round(min(0.89, 0.70 + (s - 6) * 0.04), 2)) if s >= 6
                      else ("MODERATE", round(0.45 + (s - 3) * 0.08, 2)) if s >= 3
                      else ("LOW", round(0.15 + s * 0.08, 2)))
    dept, rec = PROFILES[lvl]
    return {"urgency_level": lvl, "urgency_score": score, "department": dept, "recommendation": rec}


@dataclass
class TriageState:
    text: str
    has_text: bool
    vitals: Optional[Dict[str, Any]] = None
    rf_done: bool = False
    red_flags: List[str] = field(default_factory=list)
    immediate_risk: bool = False
    sev_done: bool = False
    severity: Optional[int] = None
    matched: List[str] = field(default_factory=list)
    model_done: bool = False
    model_features: Optional[Dict[str, Any]] = None
    model_out: Optional[Dict[str, Any]] = None
    model_err: Optional[str] = None
    model_status: str = "not_used"
    cls: Optional[Dict[str, Any]] = None
    review: bool = True
    done: bool = False
    decision: Optional[Dict[str, Any]] = None


class TriageAgent:
    """ReAct (Think -> Act -> Observe) agent calling `model_engine` as a tool."""

    def __init__(self, max_steps: int = 5, verbose: bool = True, model_fn: Callable = model_engine) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps, self.verbose, self.model_fn = max_steps, verbose, model_fn
        self.tool_schemas = [MODEL_TOOL_SCHEMA]
        self.tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "assess_red_flags": lambda symptoms: {"red_flags": (fl := _find_matches(symptoms, list(RED_FLAGS))), "immediate_risk": bool(fl)},
            "score_severity": lambda symptoms: {"matched": (m := _find_matches(symptoms, list(SEVERITY))), "severity": min(10, sum(SEVERITY[x] for x in m))},
            "call_model_engine": lambda features: call_model_engine_tool(features, self.model_fn),
            "finalize_triage": lambda **kw: {"status": "FINALIZED", **kw},
        }

    def think(self, s: TriageState) -> Tuple[str, str, Dict[str, Any]]:
        if not s.has_text:
            s.model_status = "skipped_empty"
            return ("Empty intake; escalating.", "finalize_triage",
                    {**rule_fallback([], None, False), "rationale": "No symptoms provided.",
                     "model_status": s.model_status, "requires_manual_review": True})
        if not s.rf_done:
            return ("Screen for red flags first.", "assess_red_flags", {"symptoms": s.text})
        if not s.immediate_risk and not s.sev_done:
            return ("No red flags; score severity.", "score_severity", {"symptoms": s.text})
        if not s.model_done:
            feats = format_model_features(s.text, s.red_flags, s.matched, s.severity, s.vitals)
            msg = f"Red flags {s.red_flags}; call model_engine." if s.immediate_risk else f"Severity {s.severity}/10; call model_engine."
            return (msg, "call_model_engine", {"features": feats})

        cls = s.cls or rule_fallback(s.red_flags, s.severity, True)
        if s.model_status == "ok" and s.model_out:
            mo = s.model_out
            note = f"model_engine='{mo['urgency']}' (prob={mo['urgent_probability']}, conf={mo['confidence']})."
            if s.immediate_risk and mo["prediction"] == 0:
                note += " Safety override: CRITICAL."
        else:
            note = f"model_engine error ({s.model_err}); rule-based fallback used."
        if s.red_flags:
            note += f" Red flags: {', '.join(s.red_flags)}."
        return (f"Finalizing as {cls['urgency_level']}.", "finalize_triage",
                {**cls, "rationale": note, "model_status": s.model_status, "requires_manual_review": s.review})

    def act(self, action: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.tools[action](**args) if action in self.tools else {"status": "ERROR", "error": f"Unknown tool: {action}"}

    def observe(self, action: str, args: Dict[str, Any], obs: Dict[str, Any], s: TriageState) -> None:
        if action == "assess_red_flags":
            s.rf_done, s.red_flags, s.immediate_risk = True, obs["red_flags"], obs["immediate_risk"]
        elif action == "score_severity":
            s.sev_done, s.matched, s.severity = True, obs["matched"], obs["severity"]
        elif action == "call_model_engine":
            s.model_done, s.model_features = True, args.get("features")
            if obs.get("status") == "OK":
                s.model_status, s.model_out = "ok", obs
                prob, pred = obs["urgent_probability"], obs["prediction"]
                lvl = "CRITICAL" if s.immediate_risk else (("HIGH" if prob >= 0.70 else "MODERATE") if pred else ("MODERATE" if (s.severity or 0) >= 3 else "LOW"))
                dept, rec = PROFILES[lvl]
                s.cls = {"urgency_level": lvl, "urgency_score": round(max(0.95, prob) if s.immediate_risk else prob, 4),
                         "department": dept, "recommendation": rec}
                s.review = obs["requires_manual_review"] or (s.immediate_risk and pred == 0)
            else:
                s.model_status, s.model_err, s.review = "fallback", obs.get("error"), True
                s.cls = rule_fallback(s.red_flags, s.severity, s.has_text)
        elif action == "finalize_triage" and obs.get("status") == "FINALIZED":
            s.done, s.decision = True, obs

    def run(self, text: str, vitals: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cleaned = (text or "").strip()
        s, history, step = TriageState(cleaned, bool(cleaned), vitals), [], 0
        if self.verbose:
            print(f"\n=== Patient: {cleaned or '<empty>'} (max_steps={self.max_steps}) ===")
        while step < self.max_steps and not s.done:
            step += 1
            thought, action, args = self.think(s)
            obs = self.act(action, args)
            self.observe(action, args, obs, s)
            history.append({"step": step, "thought": thought, "action": action, "input": args, "obs": obs})
            if self.verbose:
                print(f"[{step}/{self.max_steps}] {thought}\n  {action}({json.dumps(args)}) -> {json.dumps(obs)}")
        stop = "urgency_determined" if s.done else "max_steps_reached"
        decision = s.decision or {**rule_fallback(s.red_flags, s.severity, False), "urgency_level": "NEEDS_REVIEW",
                                  "rationale": f"Reached max_steps ({self.max_steps}).", "model_status": s.model_status, "requires_manual_review": True}
        if self.verbose:
            print(f"-> {stop} ({step}/{self.max_steps}) | {decision['urgency_level']} (score={decision['urgency_score']}, model={decision['model_status']})")
        return {"steps_taken": step, "stop_reason": stop, "model_features": s.model_features, "decision": decision, "history": history}


def main() -> None:
    demos = [
        ("Critical", "62yo male, chest pain, shortness of breath, BP 95/60, HR 122, SpO2 89%, RR 26, pain 9/10, hypertension.", model_engine),
        ("High", "38yo female, high fever 103F, persistent vomiting, dehydration, HR 108, pain 6/10.", model_engine),
        ("Mild", "25yo male, sore throat and runny nose, no fever and no chest pain.", model_engine),
        ("Invalid", "Abdominal pain and nausea.", lambda _: {"status": "success", "prediction": 1, "urgency": "non_urgent", "confidence": 1.4, "urgent_probability": 0.9, "requires_manual_review": True, "error": None}),
        ("Fallback", "55yo female, severe bleeding.", lambda _: _fallback_resp("Trained model file not found")),
        ("Exception", "45yo male, fever and vomiting.", lambda _: (_ for _ in ()).throw(RuntimeError("timeout"))),
    ]
    for label, text, fn in demos:
        print(f"\n### {label}")
        TriageAgent(max_steps=5, verbose=True, model_fn=fn).run(text)


if __name__ == "__main__":
    main()
