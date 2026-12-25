"""Arogya Mitra Triage System — End-to-End Orchestrator (AAI-0002-W5-04).

Integrates:
- `data_service` / `agent_logic.data_adapter`: cleans intake & builds 11 features
- `ml_service.predict` / `agent_logic.model_engine`: validates & invokes model
- `agent_logic.triage_agent`: runs ReAct loop & appends to logs/agent_history.json
"""
from __future__ import annotations

import json
from pathlib import Path

from agent_logic import LOG_PATH, MODEL_FEATURES, TriageAgent, mock_predict, predict
from agent_logic.model_engine import fallback_response


def run_end_to_end_demo() -> None:
    sample_cases = [
        (
            "Structured Intake (Critical - HTML/format cleanup via data_adapter)",
            {
                "patient_id": "  P-101 ",
                "age": "62",
                "gender": "m",
                "temperature_c": 37.2,
                "heart_rate": 122,
                "systolic_bp": 95,
                "diastolic_bp": 60,
                "spo2": 89,
                "respiratory_rate": 26,
                "pain_level": 9,
                "chronic_condition": 1,
                "chief_complaint": "<b>Chest pain</b> and shortness of breath",
            },
            predict,
        ),
        (
            "Free-Text Intake (Mild - negation respected, mock backend)",
            "25yo male, mild sore throat, runny nose, no fever, no chest pain.",
            mock_predict,
        ),
        (
            "Model Fallback Test (safe escalation)",
            "55yo female, severe bleeding from forearm.",
            lambda _f: fallback_response("Trained model file not found"),
        ),
    ]

    results = []
    for label, payload, fn in sample_cases:
        print(f"### {label}")
        agent = TriageAgent(max_steps=5, verbose=True, model_fn=fn, log_path=LOG_PATH)
        results.append(agent.run(payload))

    assert tuple(results[0]["model_features"].keys()) == MODEL_FEATURES
    assert results[0]["patient_id"] == "P-101"
    assert results[0]["final_decision"]["urgency_level"] == "CRITICAL"
    assert results[0]["model_output"]["status"] in ("OK", "FALLBACK")
    assert results[1]["final_decision"]["urgency_level"] == "LOW"
    assert results[2]["final_decision"]["urgency_level"] == "CRITICAL"
    assert results[2]["final_decision"]["model_status"] == "fallback"

    logs = json.loads(Path(LOG_PATH).read_text("utf-8"))
    assert isinstance(logs, list) and len(logs) >= len(sample_cases)
    print(f"End-to-end integration PASSED ({len(sample_cases)} cases, {len(logs)} total log entries in {LOG_PATH}).")


if __name__ == "__main__":
    run_end_to_end_demo()
