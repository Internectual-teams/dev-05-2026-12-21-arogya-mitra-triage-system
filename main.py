"""Arogya Mitra Triage System — Core ReAct Agent Loop (Ticket 1).

Sahyadri Regional Hospital Network | Team-gamma | Agentic AI Orchestrator

Implements a Think -> Act -> Observe (ReAct) agent loop that:
1. Accepts a raw patient symptom description.
2. Iterates up to `max_steps`, choosing and invoking mocked triage tools.
3. Logs Thought, Action, and Observation at every step.
4. Stops immediately once patient urgency is determined (or `max_steps` is hit).

Note: Triage tools are mocked for Ticket 1 and designed to be replaced with
ensemble ML models and LLM-backed reasoning in subsequent tickets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Keyword rules for mocked clinical triage tools
# ---------------------------------------------------------------------------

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
    # High-acuity non-red-flag symptoms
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
    # Moderate symptoms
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
    # Mild / routine symptoms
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

NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|denies|denied|without|negative for|free of)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)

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


def _find_affirmative_matches(text: str, terms: List[str]) -> List[str]:
    """Return terms present in `text` that are not immediately negated."""
    lowered = text.lower()
    matched: List[str] = []
    seen_spans: List[Tuple[int, int]] = []

    # Check longer phrases first so overlapping sub-phrases are not double-counted
    for term in sorted(terms, key=len, reverse=True):
        pattern = re.compile(r"\b" + re.escape(term) + r"\b", re.IGNORECASE)
        for match in pattern.finditer(lowered):
            start, end = match.span()
            if any(s <= start and end <= e for s, e in seen_spans):
                continue
            prefix = lowered[max(0, start - 32) : start]
            if NEGATION_PATTERN.search(prefix):
                continue
            matched.append(term)
            seen_spans.append((start, end))
            break
    return matched


# ---------------------------------------------------------------------------
# Mocked triage tools
# ---------------------------------------------------------------------------


def assess_vital_red_flags(symptoms: str) -> Dict[str, Any]:
    """Mock tool: scan patient symptoms for life-threatening red flags."""
    detected_terms = _find_affirmative_matches(symptoms, list(RED_FLAG_KEYWORDS.keys()))
    reasons = [RED_FLAG_KEYWORDS[term] for term in detected_terms]
    has_red_flag = len(detected_terms) > 0
    return {
        "tool": "assess_vital_red_flags",
        "red_flags": detected_terms,
        "clinical_concerns": sorted(set(reasons)),
        "immediate_risk": has_red_flag,
    }


def score_symptom_severity(symptoms: str) -> Dict[str, Any]:
    """Mock tool: compute a symptom severity score (0-10) for non-critical cases."""
    matched_terms = _find_affirmative_matches(symptoms, list(SEVERITY_SCORES.keys()))
    raw_score = sum(SEVERITY_SCORES[term] for term in matched_terms)
    severity_score = min(10, raw_score)
    return {
        "tool": "score_symptom_severity",
        "matched_symptoms": matched_terms,
        "severity_score": severity_score,
        "scale": "0-10",
    }


def classify_urgency(
    red_flags: List[str],
    severity_score: Optional[int],
    symptoms_provided: bool,
) -> Dict[str, Any]:
    """Mock tool: map observed clinical findings to a triage urgency tier."""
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
        "tool": "classify_urgency",
        "urgency_level": urgency_level,
        "urgency_score": urgency_score,
        "department": profile["department"],
        "recommendation": profile["recommendation"],
    }


def finalize_triage(
    urgency_level: str,
    urgency_score: float,
    department: str,
    recommendation: str,
    rationale: str,
) -> Dict[str, Any]:
    """Mock terminal tool: record the final triage decision and end the loop."""
    return {
        "tool": "finalize_triage",
        "status": "FINALIZED",
        "urgency_level": urgency_level,
        "urgency_score": urgency_score,
        "department": department,
        "recommendation": recommendation,
        "rationale": rationale,
    }


TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "assess_vital_red_flags": assess_vital_red_flags,
    "score_symptom_severity": score_symptom_severity,
    "classify_urgency": classify_urgency,
    "finalize_triage": finalize_triage,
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
    red_flags_checked: bool = False
    red_flags: List[str] = field(default_factory=list)
    clinical_concerns: List[str] = field(default_factory=list)
    immediate_risk: bool = False
    severity_checked: bool = False
    severity_score: Optional[int] = None
    matched_symptoms: List[str] = field(default_factory=list)
    classification: Optional[Dict[str, Any]] = None
    urgency_determined: bool = False
    final_decision: Optional[Dict[str, Any]] = None


class TriageAgent:
    """ReAct (Reason + Act) orchestrator for Arogya Mitra patient triage."""

    def __init__(self, max_steps: int = 5, verbose: bool = True) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.max_steps = max_steps
        self.verbose = verbose
        self.tools = TOOL_REGISTRY

    def think(self, state: TriageState) -> Tuple[str, str, Dict[str, Any]]:
        """Reason about clinical risk and select the next mocked triage tool."""
        if not state.symptoms_provided:
            thought = (
                "The patient description is empty or missing clinical details. "
                "I should classify this intake as needing more information so a nurse "
                "can gather symptoms safely."
            )
            if state.classification is None:
                return (
                    thought,
                    "classify_urgency",
                    {
                        "red_flags": [],
                        "severity_score": None,
                        "symptoms_provided": False,
                    },
                )
            return (
                "Missing-information classification is ready. I will finalize the triage record.",
                "finalize_triage",
                {
                    "urgency_level": state.classification["urgency_level"],
                    "urgency_score": state.classification["urgency_score"],
                    "department": state.classification["department"],
                    "recommendation": state.classification["recommendation"],
                    "rationale": "No symptom description provided; nurse intake required.",
                },
            )

        # Step 1: Always screen for life-threatening red flags first.
        if not state.red_flags_checked:
            thought = (
                "First, I need to screen the patient description for critical red-flag "
                "symptoms (e.g., chest pain, breathing distress, stroke signs) before "
                "considering routine scoring."
            )
            return (
                thought,
                "assess_vital_red_flags",
                {"symptoms": state.patient_description},
            )

        # Branch: Fast-track critical cases directly to urgency classification.
        if state.immediate_risk and state.classification is None:
            flags = ", ".join(state.red_flags)
            thought = (
                f"Red-flag symptoms detected ({flags}). This poses an immediate clinical "
                "risk, so I will bypass routine severity scoring and classify urgency now."
            )
            return (
                thought,
                "classify_urgency",
                {
                    "red_flags": state.red_flags,
                    "severity_score": None,
                    "symptoms_provided": True,
                },
            )

        # Non-critical path: Score overall symptom severity.
        if not state.immediate_risk and not state.severity_checked:
            thought = (
                "No immediate red-flag symptoms were found. Next, I should score the "
                "severity of the remaining symptoms to distinguish urgent vs. routine care."
            )
            return (
                thought,
                "score_symptom_severity",
                {"symptoms": state.patient_description},
            )

        # Classify urgency once evidence is collected.
        if state.classification is None:
            matched = (
                ", ".join(state.matched_symptoms)
                if state.matched_symptoms
                else "no specific high-risk keywords"
            )
            thought = (
                f"I have observed no red flags and a severity score of "
                f"{state.severity_score}/10 ({matched}). I now have enough evidence "
                "to classify the patient's urgency tier."
            )
            return (
                thought,
                "classify_urgency",
                {
                    "red_flags": state.red_flags,
                    "severity_score": state.severity_score,
                    "symptoms_provided": True,
                },
            )

        # Finalize triage to trigger the stop condition.
        level = state.classification["urgency_level"]
        score = state.classification["urgency_score"]
        if state.immediate_risk:
            rationale = (
                f"Immediate red flags identified: {', '.join(state.red_flags)} "
                f"({'; '.join(state.clinical_concerns)})."
            )
        elif state.matched_symptoms:
            rationale = (
                f"No red flags detected; matched symptoms ({', '.join(state.matched_symptoms)}) "
                f"yielded severity score {state.severity_score}/10."
            )
        else:
            rationale = (
                "No red flags or severe symptom keywords detected; assigned conservative "
                "routine triage with recommendation to reassess if symptoms worsen."
            )

        thought = (
            f"Urgency has been classified as {level} (score={score}). "
            "I will finalize the triage decision and stop the agent loop."
        )
        return (
            thought,
            "finalize_triage",
            {
                "urgency_level": level,
                "urgency_score": score,
                "department": state.classification["department"],
                "recommendation": state.classification["recommendation"],
                "rationale": rationale,
            },
        )

    def act(self, action_name: str, action_input: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the selected tool from the tool registry."""
        tool_fn = self.tools.get(action_name)
        if tool_fn is None:
            return {"error": f"Unknown tool requested: {action_name}"}
        return tool_fn(**action_input)

    def observe(
        self,
        action_name: str,
        observation: Dict[str, Any],
        state: TriageState,
    ) -> None:
        """Update agent state from the tool observation and check stop condition."""
        if "error" in observation:
            return

        if action_name == "assess_vital_red_flags":
            state.red_flags_checked = True
            state.red_flags = observation.get("red_flags", [])
            state.clinical_concerns = observation.get("clinical_concerns", [])
            state.immediate_risk = bool(observation.get("immediate_risk", False))

        elif action_name == "score_symptom_severity":
            state.severity_checked = True
            state.severity_score = observation.get("severity_score", 0)
            state.matched_symptoms = observation.get("matched_symptoms", [])

        elif action_name == "classify_urgency":
            state.classification = observation

        elif action_name == "finalize_triage":
            if observation.get("status") == "FINALIZED":
                state.urgency_determined = True
                state.final_decision = observation

    def _log_step(self, record: AgentStep) -> None:
        """Print a readable Thought/Action/Observation trace for the step."""
        if not self.verbose:
            return
        formatted_input = json.dumps(record.action_input)
        formatted_obs = json.dumps(record.observation)
        print(f"--- Step {record.step}/{self.max_steps} ---")
        print(f"Thought: {record.thought}")
        print(f"Action: {record.action}({formatted_input})")
        print(f"Observation: {formatted_obs}")

    def run(self, patient_description: str) -> Dict[str, Any]:
        """Run the Think -> Act -> Observe loop until urgency is determined or max_steps."""
        cleaned = (patient_description or "").strip()
        state = TriageState(
            patient_description=cleaned,
            symptoms_provided=bool(cleaned),
        )
        history: List[AgentStep] = []

        if self.verbose:
            print("=" * 70)
            print("Arogya Mitra Triage Agent")
            print(f"Patient Description: {cleaned if cleaned else '<empty>'}")
            print(f"Max Steps: {self.max_steps}")
            print("=" * 70)

        step = 0
        while step < self.max_steps and not state.urgency_determined:
            step += 1

            # 1. Think
            thought, action_name, action_input = self.think(state)

            # 2. Act
            observation = self.act(action_name, action_input)

            # 3. Observe
            self.observe(action_name, observation, state)

            # 4. Log and record step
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
            }

        if self.verbose:
            print("-" * 70)
            print(f"Stop Reason: {stop_reason} (steps used: {step}/{self.max_steps})")
            print(
                f"Final Urgency: {result['urgency_level']} "
                f"(score={result['urgency_score']})"
            )
            print(f"Department: {result['department']}")
            print(f"Recommendation: {result['recommendation']}")
            print(f"Rationale: {result['rationale']}")
            print("=" * 70)
            print()

        return {
            "patient_description": cleaned,
            "steps_taken": step,
            "max_steps": self.max_steps,
            "stop_reason": stop_reason,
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
    sample_cases = [
        {
            "label": "Case 1: Critical / Red-Flag Symptoms",
            "description": (
                "62-year-old male with crushing chest pain radiating to left arm "
                "and severe shortness of breath."
            ),
            "max_steps": 5,
        },
        {
            "label": "Case 2: High-Acuity Non-Red-Flag Symptoms",
            "description": (
                "Patient has high fever of 103F, persistent vomiting, and dehydration "
                "since yesterday."
            ),
            "max_steps": 5,
        },
        {
            "label": "Case 3: Mild / Routine Symptoms (with negation)",
            "description": (
                "Mild sore throat and runny nose for 2 days, no fever and no chest pain."
            ),
            "max_steps": 5,
        },
        {
            "label": "Case 4: max_steps Guard Demonstration",
            "description": "Patient reports moderate abdominal pain and nausea since morning.",
            "max_steps": 2,
        },
    ]

    for case in sample_cases:
        print(f"### {case['label']}")
        agent = TriageAgent(max_steps=case["max_steps"], verbose=True)
        agent.run(case["description"])


if __name__ == "__main__":
    main()
