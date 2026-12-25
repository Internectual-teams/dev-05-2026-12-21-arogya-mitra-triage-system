"""Arogya Mitra Triage System — ReAct Agent + Audit JSON Logging (Ticket 3)."""
from datetime import datetime, timezone
from pathlib import Path
import json, math, re, uuid

try:
    from ml_service.predict import get_prediction as _repo_predict
except ImportError:
    _repo_predict = None

LOG_PATH = Path("logs/agent_history.json")
NUM_KEYS = ("age", "temperature", "heart_rate", "systolic_bp", "diastolic_bp", "spo2", "respiratory_rate", "pain_level", "chronic_condition")
CAT_KEYS = ("gender", "symptom")
FEATURES = NUM_KEYS + CAT_KEYS
RESP_KEYS = ("status", "prediction", "urgency", "confidence", "urgent_probability", "requires_manual_review", "error")
DEFAULTS = {"age": 40, "temperature": 37.0, "heart_rate": 80, "systolic_bp": 120, "diastolic_bp": 80,
            "spo2": 98, "respiratory_rate": 16, "pain_level": 2, "chronic_condition": 0, "gender": "Unknown", "symptom": "General"}
NEG_RE = re.compile(r"\b(?:no|not|denies|without)\s+(?:\w+\s+){0,2}$", re.I)
RED_FLAGS = ("chest pain", "shortness of breath", "difficulty breathing", "unconscious", "stroke", "severe bleeding", "seizure", "fainting")
SEVERITY = {"high fever": 3, "103f": 3, "persistent vomiting": 3, "dehydration": 3, "fever": 2, "abdominal pain": 2, "vomiting": 2, "nausea": 1, "cough": 1, "sore throat": 1, "runny nose": 1, "headache": 1}
SYM_MAP = (("chest pain", "Chest Pain"), ("shortness of breath", "Breathing Difficulty"), ("abdominal pain", "Abdominal Pain"), ("fever", "Fever"), ("headache", "Headache"), ("cough", "Cough"))
PROFILES = {"CRITICAL": ("Emergency Bay", "Immediate review."), "HIGH": ("Urgent OPD", "Within 15-30 min."), "MODERATE": ("Priority OPD", "Within 1-2 hours."), "LOW": ("Routine OPD", "Standard queue."), "NEEDS_INFO": ("Intake Desk", "Gather vitals.")}
MODEL_TOOL_SCHEMA = {"name": "call_model_engine", "description": "Calls ml_service.predict.get_prediction with 11 features.", "parameters": {"type": "object", "required": ["features"], "properties": {"features": {"type": "object", "required": list(FEATURES)}}}}


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def save_audit_log(entry, log_path=LOG_PATH):
    """Append triage session entry to logs/agent_history.json (atomic write)."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        loaded = json.loads(path.read_text("utf-8")) if path.is_file() else []
        records = loaded if isinstance(loaded, list) else []
    except (json.JSONDecodeError, OSError):
        records = []
    records.append(entry)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(records, indent=2, ensure_ascii=False), "utf-8")
    tmp.replace(path)
    return len(records)


def find_matches(text, terms):
    low = text.lower()
    return [t for t in sorted(terms, key=len, reverse=True) if any(not NEG_RE.search(low[max(0, m.start() - 32):m.start()]) for m in re.finditer(r"\b" + re.escape(t) + r"\b", low))]


def format_features(text, red_flags, matched, severity, vitals=None):
    f = dict(DEFAULTS)
    if m := re.search(r"\b(\d{1,3})\s*(?:-?year-?old|yo)\b", text, re.I): f["age"] = min(120, int(m.group(1)))
    if re.search(r"\b(?:male|man)\b", text, re.I): f["gender"] = "Male"
    elif re.search(r"\b(?:female|woman)\b", text, re.I): f["gender"] = "Female"
    if m := re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*°?f\b", text, re.I): f["temperature"] = round((float(m.group(1)) - 32) * 5 / 9, 1)
    elif find_matches(text, ("high fever",)): f["temperature"] = 39.2
    elif find_matches(text, ("fever",)): f["temperature"] = 38.2
    for pat, k in ((r"\bhr\s*(\d{2,3})\b", "heart_rate"), (r"\bspo2\s*(\d{2,3})%?\b", "spo2"), (r"\brr\s*(\d{1,2})\b", "respiratory_rate")):
        if m := re.search(pat, text, re.I): f[k] = int(m.group(1))
    if m := re.search(r"\bbp\s*(\d{2,3})/(\d{2,3})\b", text, re.I): f["systolic_bp"], f["diastolic_bp"] = int(m.group(1)), int(m.group(2))
    f["pain_level"] = min(10, int(m.group(1))) if (m := re.search(r"\bpain\s*(\d{1,2})(?:/10)?\b", text, re.I)) else (8 if red_flags else min(10, severity or 2))
    f["chronic_condition"] = 1 if find_matches(text, ("diabetes", "hypertension", "asthma", "copd", "chronic")) else 0
    joined = " ".join(red_flags + matched).lower()
    f["symptom"] = next((v for k, v in SYM_MAP if k in joined), (red_flags or matched or ["General"])[0].title())
    for k, v in (vitals or {}).items():
        if k in FEATURES and v is not None: f[k] = v
    return {k: f[k] for k in FEATURES}


def _fb(err):
    return {"status": "fallback", "prediction": None, "urgency": "unknown", "confidence": None, "urgent_probability": None, "requires_manual_review": True, "error": err}


def _prob(v):
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1


def mock_get_prediction(f):
    if not isinstance(f, dict) or set(f) != set(FEATURES): return _fb("Exact 11 features required")
    if any(isinstance(f[k], bool) or not isinstance(f[k], (int, float)) or not math.isfinite(f[k]) for k in NUM_KEYS): return _fb("Invalid num")
    if any(not isinstance(f[k], str) or not f[k].strip() for k in CAT_KEYS): return _fb("Invalid cat")
    z = 0.04*(f["age"]-50) + 0.06*(f["heart_rate"]-95) - 0.22*(f["spo2"]-94) + 0.35*(f["pain_level"]-4) + 0.6*max(0, f["temperature"]-37.8) + 0.5*f["chronic_condition"] + (2.2 if f["symptom"].lower() in ("chest pain", "breathing difficulty", "severe bleeding") else 0)
    p = 1 / (1 + math.exp(-max(-20, min(20, z))))
    pred = int(p >= 0.5)
    return {"status": "success", "prediction": pred, "urgency": "urgent" if pred else "non_urgent", "confidence": round(p if pred else 1-p, 4), "urgent_probability": round(p, 4), "requires_manual_review": True, "error": None}


def model_engine(features):
    return _repo_predict(features) if _repo_predict else mock_get_prediction(features)


def validate_response(r):
    if not isinstance(r, dict) or not all(k in r for k in RESP_KEYS): return False, "Missing response keys"
    if r["status"] == "fallback": return True, None
    if r["status"] != "success": return False, f"Bad status: {r['status']!r}"
    pred = r["prediction"]
    if isinstance(pred, bool) or pred not in (0, 1) or r["urgency"] != ("urgent" if pred else "non_urgent"): return False, "Bad prediction/urgency"
    if not (_prob(r["confidence"]) and _prob(r["urgent_probability"]) and isinstance(r["requires_manual_review"], bool)): return False, "Bad probabilities/review flag"
    return True, None


def call_model_engine_tool(features, model_fn):
    req = MODEL_TOOL_SCHEMA["parameters"]["properties"]["features"]["required"]
    if not isinstance(features, dict) or set(features) != set(req): return {"status": "ERROR", "error": "Schema mismatch"}
    try: raw = model_fn(features)
    except Exception as exc: return {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
    ok, err = validate_response(raw)
    if not ok: return {"status": "ERROR", "error": err}
    if raw["status"] == "fallback": return {"status": "FALLBACK", "error": raw.get("error") or "Fallback"}
    return {"status": "OK", **{k: raw[k] for k in ("prediction", "urgency", "confidence", "urgent_probability", "requires_manual_review")}}


def rule_fallback(red_flags, severity, has_text):
    lvl, score = ("NEEDS_INFO", 0.0) if not has_text else (("CRITICAL", 0.95) if red_flags else ("HIGH", 0.78) if (severity or 0) >= 6 else ("MODERATE", 0.50) if (severity or 0) >= 3 else ("LOW", 0.20))
    return {"urgency_level": lvl, "urgency_score": score, "department": PROFILES[lvl][0], "recommendation": PROFILES[lvl][1]}


class TriageAgent:
    def __init__(self, max_steps=5, verbose=True, model_fn=model_engine, log_path=LOG_PATH):
        if max_steps < 1: raise ValueError("max_steps must be >= 1")
        self.max_steps, self.verbose, self.model_fn, self.log_path = max_steps, verbose, model_fn, log_path
        self.tools = {
            "assess_red_flags": lambda symptoms: {"red_flags": (fl := find_matches(symptoms, RED_FLAGS)), "risk": bool(fl)},
            "score_severity": lambda symptoms: {"matched": (m := find_matches(symptoms, SEVERITY)), "severity": min(10, sum(SEVERITY[x] for x in m))},
            "call_model_engine": lambda features: call_model_engine_tool(features, self.model_fn),
            "finalize_triage": lambda **kw: {"status": "FINALIZED", **kw},
        }

    def think(self, s):
        if not s["text"]:
            s["mstatus"] = "skipped_empty"
            return "Empty intake.", "finalize_triage", {**rule_fallback([], None, False), "rationale": "No symptoms.", "model_status": "skipped_empty", "requires_manual_review": True}
        if not s["rf_done"]: return "Screen red flags.", "assess_red_flags", {"symptoms": s["text"]}
        if not s["risk"] and not s["sev_done"]: return "Score severity.", "score_severity", {"symptoms": s["text"]}
        if not s["m_done"]:
            return "Call model_engine.", "call_model_engine", {"features": format_features(s["text"], s["red_flags"], s["matched"], s["severity"], s["vitals"])}
        cls = s["cls"] or rule_fallback(s["red_flags"], s["severity"], True)
        note = (f"model={s['mout']['urgency']} prob={s['mout']['urgent_probability']} conf={s['mout']['confidence']}." if s["mstatus"] == "ok" else f"model_engine error ({s['merr']}); fallback used.")
        if s["risk"] and s["mstatus"] == "ok" and s["mout"]["prediction"] == 0: note += " Safety override: CRITICAL."
        return f"Finalize {cls['urgency_level']}.", "finalize_triage", {**cls, "rationale": note, "model_status": s["mstatus"], "requires_manual_review": s["review"]}

    def act(self, action, args):
        return self.tools[action](**args) if action in self.tools else {"status": "ERROR", "error": f"Unknown tool: {action}"}

    def observe(self, action, args, obs, s):
        if action == "assess_red_flags": s["rf_done"], s["red_flags"], s["risk"] = True, obs["red_flags"], obs["risk"]
        elif action == "score_severity": s["sev_done"], s["matched"], s["severity"] = True, obs["matched"], obs["severity"]
        elif action == "call_model_engine":
            s["m_done"], s["features"], s["model_output"] = True, args.get("features"), obs
            if obs.get("status") == "OK":
                s["mstatus"], s["mout"] = "ok", obs
                p, pred = obs["urgent_probability"], obs["prediction"]
                lvl = "CRITICAL" if s["risk"] else (("HIGH" if p >= 0.7 else "MODERATE") if pred else ("MODERATE" if (s["severity"] or 0) >= 3 else "LOW"))
                s["cls"] = {"urgency_level": lvl, "urgency_score": round(max(0.95, p) if s["risk"] else p, 4), "department": PROFILES[lvl][0], "recommendation": PROFILES[lvl][1]}
                s["review"] = obs["requires_manual_review"] or (s["risk"] and pred == 0)
            else:
                s["mstatus"], s["merr"], s["review"] = "fallback", obs.get("error"), True
                s["cls"] = rule_fallback(s["red_flags"], s["severity"], bool(s["text"]))
        elif action == "finalize_triage" and obs.get("status") == "FINALIZED": s["done"], s["decision"] = True, obs

    def run(self, text, vitals=None):
        cleaned, started_at, session_id = (text or "").strip(), _now_iso(), uuid.uuid4().hex[:8]
        s = {"text": cleaned, "vitals": vitals, "rf_done": False, "red_flags": [], "risk": False, "sev_done": False, "severity": None, "matched": [], "m_done": False, "features": None, "model_output": None, "mout": None, "merr": None, "mstatus": "not_used", "cls": None, "review": True, "done": False, "decision": None}
        steps, step = [], 0
        while step < self.max_steps and not s["done"]:
            step += 1
            thought, action, args = self.think(s)
            obs = self.act(action, args)
            self.observe(action, args, obs, s)
            steps.append({"step": step, "timestamp": _now_iso(), "thought": thought, "action": action, "action_input": args, "observation": obs})
            if self.verbose: print(f"[{step}/{self.max_steps}] {thought} -> {action} -> {json.dumps(obs)}")
        stop = "urgency_determined" if s["done"] else "max_steps_reached"
        dec = s["decision"] or {**rule_fallback(s["red_flags"], s["severity"], False), "urgency_level": "NEEDS_REVIEW", "rationale": "max_steps reached.", "model_status": s["mstatus"], "requires_manual_review": True}
        entry = {"session_id": session_id, "patient_description": cleaned, "started_at": started_at, "completed_at": _now_iso(),
                 "max_steps": self.max_steps, "steps_taken": step, "stop_reason": stop, "model_features": s["features"],
                 "model_output": s["model_output"], "final_decision": dec, "steps": steps}
        total = save_audit_log(entry, self.log_path) if self.log_path is not None else None
        if self.verbose:
            print(f"=> {stop} | {dec['urgency_level']} (score={dec['urgency_score']}, model={dec['model_status']})" + (f" | logged #{total} -> {self.log_path}" if total else "") + "\n")
        return entry


def main():
    demos = [
        ("Critical", "62yo male, chest pain, shortness of breath, BP 95/60, HR 122, SpO2 89%, RR 26, pain 9/10, hypertension.", model_engine),
        ("Mild", "25yo male, sore throat, runny nose, no fever, no chest pain.", model_engine),
        ("Invalid", "Abdominal pain and nausea.", lambda _: {"status": "success", "prediction": 1, "urgency": "non_urgent", "confidence": 1.4, "urgent_probability": 0.9, "requires_manual_review": True, "error": None}),
    ]
    for label, text, fn in demos:
        print(f"### {label}")
        TriageAgent(max_steps=5, verbose=True, model_fn=fn).run(text)


if __name__ == "__main__":
    main()
