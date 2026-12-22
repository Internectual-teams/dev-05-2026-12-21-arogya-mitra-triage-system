"""Generate a noisy patient intake CSV dataset for triage data-cleaning tests."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List

COLUMNS: List[str] = [
    "patient_id",
    "age",
    "symptoms",
    "vitals_binary",
    "urgency_label",
]

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "raw_intake.csv"

_HIGH_RISK_SYMPTOMS = [
    "chest pain, shortness of breath",
    "severe abdominal pain, vomiting",
    "slurred speech, sudden weakness",
    "wheezing, severe chest tightness",
    "high fever, confusion, rapid breathing",
    "dizziness, palpitations, fainting",
]

_MEDIUM_RISK_SYMPTOMS = [
    "high fever, chills, body ache",
    "persistent cough, moderate shortness of breath",
    "migraine, blurred vision, nausea",
    "deep laceration on forearm, bleeding",
    "acute lower back pain, numbness",
    "ear pain, fever, dizziness",
]

_LOW_RISK_SYMPTOMS = [
    "mild headache, fatigue",
    "sore throat, runny nose",
    "sprained ankle, mild swelling",
    "minor cut on hand",
    "seasonal allergies, sneezing",
    "mild rash on arm",
]

_MALFORMED_AGES = [
    "forty-five",
    "thirty-two",
    "sixty-eight",
    "twenty-four",
    "55 yrs",
    " 42 ",
    "70 years",
    "unknown",
]


def _pick_symptoms_and_urgency(rng: random.Random) -> tuple[str, str, str]:
    """Return (symptoms, vitals_binary, urgency_label) with realistic correlation."""
    roll = rng.random()
    if roll < 0.30:
        symptoms = rng.choice(_HIGH_RISK_SYMPTOMS)
        vitals = "1" if rng.random() < 0.85 else "0"
        urgency = "High"
    elif roll < 0.65:
        symptoms = rng.choice(_MEDIUM_RISK_SYMPTOMS)
        vitals = "1" if rng.random() < 0.45 else "0"
        urgency = "Medium"
    else:
        symptoms = rng.choice(_LOW_RISK_SYMPTOMS)
        vitals = "1" if rng.random() < 0.10 else "0"
        urgency = "Low"
    return symptoms, vitals, urgency


def generate_raw_intake_rows(
    num_unique_rows: int = 50,
    num_duplicates: int = 5,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Build synthetic patient intake rows with intentional data quality issues.

    Injects:
    - Valid rows across High, Medium, and Low urgency levels
    - Missing values in the ``symptoms`` column
    - Formatting errors in the ``age`` column (e.g., ``'forty-five'``, ``'55 yrs'``)
    - Exact duplicate rows
    """
    if num_unique_rows < 10:
        raise ValueError("num_unique_rows must be at least 10 to inject all noise types.")
    if num_duplicates < 1:
        raise ValueError("num_duplicates must be at least 1.")

    rng = random.Random(seed)
    rows: List[Dict[str, str]] = []

    for idx in range(num_unique_rows):
        patient_id = f"SRH-{1001 + idx}"
        age = str(rng.randint(18, 86))
        symptoms, vitals, urgency = _pick_symptoms_and_urgency(rng)
        rows.append(
            {
                "patient_id": patient_id,
                "age": age,
                "symptoms": symptoms,
                "vitals_binary": vitals,
                "urgency_label": urgency,
            }
        )

    # Inject formatting errors in 'age' on distinct rows
    age_error_indices = rng.sample(range(num_unique_rows), k=min(len(_MALFORMED_AGES), num_unique_rows // 5))
    for i, row_idx in enumerate(age_error_indices):
        rows[row_idx]["age"] = _MALFORMED_AGES[i]

    # Inject missing values in 'symptoms' on distinct rows
    remaining_indices = [i for i in range(num_unique_rows) if i not in age_error_indices]
    missing_symptom_indices = rng.sample(remaining_indices, k=min(6, len(remaining_indices)))
    for row_idx in missing_symptom_indices:
        rows[row_idx]["symptoms"] = ""

    # Append exact duplicate rows and shuffle so duplicates appear throughout the file
    duplicate_sources = rng.sample(rows, k=min(num_duplicates, len(rows)))
    for dup in duplicate_sources:
        rows.append(dict(dup))

    rng.shuffle(rows)
    return rows


def generate_raw_intake_csv(
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    num_unique_rows: int = 50,
    num_duplicates: int = 5,
    seed: int = 42,
) -> Path:
    """Write the noisy patient intake dataset to ``output_path`` and return the path."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    rows = generate_raw_intake_rows(
        num_unique_rows=num_unique_rows,
        num_duplicates=num_duplicates,
        seed=seed,
    )

    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return target
