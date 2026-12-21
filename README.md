# Arogya Mitra Triage System

**Team-gamma** · Internectual Project Team · Sprint 2026-12-21 to 2026-12-25

## Client: Sahyadri Regional Hospital Network

Sahyadri Regional Hospital Network is struggling with patient intake delays at their emergency outpatient departments. They have historical patient data and triage notes but lack a systematic way to predict high-risk cases versus routine consultations automatically. Our team will build a triage system that processes patient intake forms and provides urgency scores to nursing staff.

**Sprint goal:** Build an intelligent triage agent that classifies patient urgency using ensemble models to optimize hospital resource allocation.

## Team and parts

- **Ajithkumar**: ML Model & Prediction Service

- **Chaithanya Kumar Mandula**: Agentic AI Orchestrator (integration owner this week)

- **Divi Venkata Jeswanth Kumar **: Data Quality & Services

- **Kunal Sable**: Software Requirements Specification (SRS) Lead

## Contract between the parts

### Repository Structure
- `/model_engine`: ML model training, hyperparameter tuning, and prediction serialization.
- `/agent_logic`: ReAct agent loop for processing patient intake and calling the ML engine.
- `/data_service`: Python scripts for data cleaning, validation, and schema enforcement.
- `/requirements_spec`: SRS documentation and requirements traceability matrix.

### Interfaces
- `model_engine` exposes `predict_urgency(features_dict)` (returns JSON: `{"urgency": "critical|urgent|routine", "score": 0.85}`).
- `agent_logic` uses a local mock of `model_engine` (dictionary-based lookup) for integration testing.
- `data_service` provides `cleaned_intake.csv` (columns: `patient_id, age, symptoms, vitals_binary, urgency_label`).

### Shared Files
| File | Produced by | Used by | Ready by | Sample Copy |
| :--- | :--- | :--- | :--- | :--- |
| `cleaned_intake.csv` | `data_service` | `model_engine` | Day 2 | `id,age,symptoms,vitals_binary,urgency_label\n1,45,chest_pain,1,critical` |
| `model_config.json` | `model_engine` | `agent_logic` | Day 4 | `{"best_model": "gradient_boosting", "threshold": 0.75}` |

### Integration
Run all scripts via a `run_all.py` orchestrator in the root. Parts are decoupled by local JSON/CSV files; Agent logic uses `unittest.mock` to simulate model outputs until day 5.

## How we work

1. Create a branch named after your ticket key (for example `aiml-07-w5-02`). Never push directly to `main`.

2. Build your ticket in your part's folder. Commit often with clear messages.

3. Open a pull request into `main` and submit the PR link on your ticket in the Internectual workspace.

4. Review one teammate's pull request every week (comment and approve).

5. The integration owner merges approved pull requests, makes everything run together, updates this README with run steps and the live demo link.



_This repository is private during the sprint and becomes public afterwards so you can show it in your portfolio._