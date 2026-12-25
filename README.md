# Arogya Mitra Triage System

**Team-gamma** · Internectual Project Team · Sprint 2026-12-21 to 2026-12-25

## Client: Sahyadri Regional Hospital Network

Sahyadri Regional Hospital Network is struggling with patient intake delays at their emergency outpatient departments. They have historical patient data and triage notes but lack a systematic way to predict high-risk cases versus routine consultations automatically. Our team built a triage system that processes patient intake forms and provides urgency scores to nursing staff.

**Sprint goal:** Build an intelligent triage agent that classifies patient urgency using ensemble models to optimize hospital resource allocation.

## Team and parts

- **Ajithkumar**: ML Model & Prediction Service (`ml_service/`)
- **Chaithanya Kumar Mandula**: Agentic AI Orchestrator (`agent_logic/`, `run_all.py` — integration owner this week)
- **Divi Venkata Jeswanth Kumar**: Data Quality & Services (`data_service/`)
- **Kunal Sable**: Software Requirements Specification (SRS) Lead

## Integrated Architecture (`AAI-0002-W5-04`)

```text
Raw Patient Input (structured dict or free text)
        │
        ▼
  agent_logic/data_adapter.py  ──► cleans HTML/noise, delegates to
                                   data_service.cleaner when present,
                                   maps exact 11 keys for ml_service
        │
        ▼
  agent_logic/triage_agent.py  ──► ReAct loop (Think → Act → Observe, max_steps)
        │                          • negation-aware red-flag screening
        │                          • symptom severity scoring
        │                          • CRITICAL safety override & fallback
        ▼
  agent_logic/model_engine.py  ──► calls ml_service.predict.get_prediction()
        │                          (or contract-identical mock if unavailable),
        │                          validates 7-key JSON response
        ▼
  logs/agent_history.json  (atomic, timestamped JSON audit trail)
```

### Schema Bridge Notes
- `data_service/cleaner.py` uses `temperature_c`, `chief_complaint`, and `"M"`/`"F"`.
- `ml_service/predict.py` requires the exact 11 features: `age`, `temperature`, `heart_rate`, `systolic_bp`, `diastolic_bp`, `spo2`, `respiratory_rate`, `pain_level`, `chronic_condition`, `gender` (`"Male"`/`"Female"`), and `symptom`.
- `agent_logic/data_adapter.py` converts between both formats cleanly without modifying either teammate's package.
- If `triage_model.pkl` has not been trained yet, `ml_service.predict.get_prediction()` returns `status="fallback"`, which the agent handles safely by escalating to rule-based triage flagged with `requires_manual_review=True`.

## How to Run

### End-to-End Integration (`run_all.py`)

```bash
python run_all.py
```

Runs 3 end-to-end cases (structured HTML-noisy critical intake, free-text mild intake with negation, and missing-model fallback), asserts all integration checks pass, and writes timestamped audit logs to `logs/agent_history.json`.

### Optional: Train the Live ML Model First

```bash
python -m ml_service.generate_synthetic
python -m ml_service.train
python run_all.py
```

### Standalone Data Generator (`PY-0002-W5-01`)

```bash
python main.py
```

### Tests

```bash
pytest
```

## How we work

1. Create a branch named after your ticket key (for example `AAI-0002-W5-04`). Never push directly to `main`.
2. Build your ticket in your part's folder. Commit often with clear messages.
3. Open a pull request into `main` and submit the PR link on your ticket in the Internectual workspace.
4. Review one teammate's pull request every week (comment and approve).
5. The integration owner merges approved pull requests, makes everything run together, and updates this README with run steps and demo details.
