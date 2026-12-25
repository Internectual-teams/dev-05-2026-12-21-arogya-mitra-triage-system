"""ReAct (Think -> Act -> Observe) triage orchestrator with JSON audit logging."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_logic.data_adapter import clean_patient_record, find_affirmative, to_model_features
from agent_logic.model_engine import MODEL_TOOL_SCHEMA, call_model_engine_tool, predict

LOG_PATH = Path("logs/agent_history.json")
RED_FLAGS = ("chest pain", "shortness of breath", "difficulty breathing", "unconscious", "stroke", "severe bleeding", "seizure", "fainting")
SEVERITY = {"high fever": 3, "103f": 3, "persistent vomiting": 3, "dehydration": 3, "fever": 2, "abdominal pain": 2, "vomiting": 2, "nausea": 1, "cough": 1, "sore throat": 1, "runny nose": 1, "headache": 1}
PROFILES = {
    "CRITICAL": ("Emergency Bay", "Immediate physician assessment."),
    "HIGH": ("Urgent OPD", "Doctor review within 15-30 min."),
    "MODERATE": ("Priority OPD", "Doctor review within 1-2 hours."),
    "LOW": ("Routine OPD", "Standard queue or self-care."),
    "NEEDS_INFO": ("Intake Desk", "Gather symptoms and vitals."),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_audit_log(entry: Dict[str, Any], log_path: Path | str = LOG_PATH) -> int:
    """Append a triage session entry atomically to `logs/agent_history.json`."""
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


def rule_fallback(red_flags: List[str], severity: Optional[int], has_text: bool) -> Dict[str, Any]:
    lvl, score = (
        ("NEEDS_INFO", 0.0) if not has_text
        else ("CRITICAL", 0.95) if red_flags
        else ("HIGH", 0.78) if (severity or 0) >= 6
        else ("MODERATE", 0.50) if (severity or 0) >= 3
        else ("LOW", 0.20)
    )
    dept, rec = PROFILES[lvl]
    return {"urgency_level": lvl, "urgency_score": score, "department": dept, "recommendation": rec}


class TriageAgent:
    """Orchestrates data_adapter, model_engine, and JSON audit logging."""

    def __init__(
        self,
        max_steps: int = 5,
        verbose: bool = True,
        model_fn: Callable[[Dict[str, Any]], Dict[str, Any]] = predict,
        log_path: Optional[Path | str] = LOG_PATH,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps, self.verbose, self.model_fn, self.log_path = max_steps, verbose, model_fn, log_path
        self.tool_schemas = [MODEL_TOOL_SCHEMA]
        self.tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "assess_red_flags": lambda symptoms: {"red_flags": (fl := find_affirmative(symptoms, RED_FLAGS)), "risk": bool(fl)},
            "score_severity": lambda symptoms: {"matched": (m := find_affirmative(symptoms, list(SEVERITY))), "severity": min(10, sum(SEVERITY[x] for x in m))},
            "call_model_engine": lambda features: call_model_engine_tool(features, self.model_fn),
            "finalize_triage": lambda **kw: {"status": "FINALIZED", **kw},
        }

    def think(self, s: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
        if not s["text"]:
            s["mstatus"] = "skipped_empty"
            return "Empty intake.", "finalize_triage", {**rule_fallback([], None, False), "rationale": "No symptoms provided.", "model_status": "skipped_empty", "requires_manual_review": True}
        if not s["rf_done"]:
            return "Screen red flags.", "assess_red_flags", {"symptoms": s["text"]}
        if not s["risk"] and not s["sev_done"]:
            return "Score symptom severity.", "score_severity", {"symptoms": s["text"]}
        if not s["m_done"]:
            feats = to_model_features(s["text"], s["red_flags"], s["matched"], s["severity"], s["record"])
            return "Call model_engine with 11 formatted features.", "call_model_engine", {"features": feats}
        cls = s["cls"] or rule_fallback(s["red_flags"], s["severity"], True)
        note = (
            f"model={s['mout']['urgency']} prob={s['mout']['urgent_probability']} conf={s['mout']['confidence']}."
            if s["mstatus"] == "ok" else f"model_engine error ({s['merr']}); fallback used."
        )
        if s["risk"] and s["mstatus"] == "ok" and s["mout"]["prediction"] == 0:
            note += " Safety override: CRITICAL."
        return f"Finalize {cls['urgency_level']}.", "finalize_triage", {**cls, "rationale": note, "model_status": s["mstatus"], "requires_manual_review": s["review"]}

    def act(self, action: str, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.tools[action](**args) if action in self.tools else {"status": "ERROR", "error": f"Unknown tool: {action}"}

    def observe(self, action: str, args: Dict[str, Any], obs: Dict[str, Any], s: Dict[str, Any]) -> None:
        if action == "assess_red_flags":
            s["rf_done"], s["red_flags"], s["risk"] = True, obs["red_flags"], obs["risk"]
        elif action == "score_severity":
            s["sev_done"], s["matched"], s["severity"] = True, obs["matched"], obs["severity"]
        elif action == "call_model_engine":
            s["m_done"], s["features"], s["model_output"] = True, args.get("features"), obs
            if obs.get("status") == "OK":
                s["mstatus"], s["mout"] = "ok", obs
                p, pred = obs["urgent_probability"], obs["prediction"]
                lvl = "CRITICAL" if s["risk"] else (("HIGH" if p >= 0.7 else "MODERATE") if pred else ("MODERATE" if (s["severity"] or 0) >= 3 else "LOW"))
                dept, rec = PROFILES[lvl]
                s["cls"] = {"urgency_level": lvl, "urgency_score": round(max(0.95, p) if s["risk"] else p, 4), "department": dept, "recommendation": rec}
                s["review"] = obs["requires_manual_review"] or (s["risk"] and pred == 0)
            else:
                s["mstatus"], s["merr"], s["review"] = "fallback", obs.get("error"), True
                s["cls"] = rule_fallback(s["red_flags"], s["severity"], bool(s["text"]))
        elif action == "finalize_triage" and obs.get("status") == "FINALIZED":
            s["done"], s["decision"] = True, obs

    def run(self, patient_input: str | Dict[str, Any]) -> Dict[str, Any]:
        record = clean_patient_record(patient_input) if isinstance(patient_input, dict) else None
        text = record["symptoms_text"] if record else (patient_input or "").strip()
        started_at, session_id = _now_iso(), uuid.uuid4().hex[:8]
        s: Dict[str, Any] = {
            "text": text, "record": record, "rf_done": False, "red_flags": [], "risk": False,
            "sev_done": False, "severity": None, "matched": [], "m_done": False,
            "features": None, "model_output": None, "mout": None, "merr": None,
            "mstatus": "not_used", "cls": None, "review": True, "done": False, "decision": None,
        }
        steps: List[Dict[str, Any]] = []
        step = 0
        while step < self.max_steps and not s["done"]:
            step += 1
            thought, action, args = self.think(s)
            obs = self.act(action, args)
            self.observe(action, args, obs, s)
            steps.append({"step": step, "timestamp": _now_iso(), "thought": thought, "action": action, "action_input": args, "observation": obs})
            if self.verbose:
                print(f"[{step}/{self.max_steps}] {thought} -> {action} -> {json.dumps(obs)}")
        stop = "urgency_determined" if s["done"] else "max_steps_reached"
        dec = s["decision"] or {**rule_fallback(s["red_flags"], s["severity"], False), "urgency_level": "NEEDS_REVIEW", "rationale": "max_steps reached.", "model_status": s["mstatus"], "requires_manual_review": True}
        entry = {
            "session_id": session_id, "patient_id": record["patient_id"] if record else "FREE_TEXT",
            "patient_description": text, "started_at": started_at, "completed_at": _now_iso(),
            "max_steps": self.max_steps, "steps_taken": step, "stop_reason": stop,
            "model_features": s["features"], "model_output": s["model_output"],
            "final_decision": dec, "steps": steps,
        }
        total = save_audit_log(entry, self.log_path) if self.log_path is not None else None
        if self.verbose:
            suffix = f" | logged #{total} -> {self.log_path}" if total else ""
            print(f"=> {stop} | {dec['urgency_level']} (score={dec['urgency_score']}, model={dec['model_status']}){suffix}\n")
        return entry
