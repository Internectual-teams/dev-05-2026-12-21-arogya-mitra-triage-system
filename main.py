"""PY-0002-W5-02: Implement Robust Data Cleaning Pipeline"""

from pathlib import Path

import pandas as pd

from data_service.cleaner import (
    clean_dataframe,
    run_cleaning_pipeline,
    save_cleaned_data,
)

_CANDIDATE_INPUTS = (
    Path("raw_intake.csv"),
    Path("datasets/clinic_appointments.csv"),
)

_FALLBACK_SAMPLE = [
    {
        "patient_id": "SRH-001",
        "age": "58",
        "gender": "M",
        "symptoms": "Chest Pain, Sweating",
        "heart_rate": "112",
        "temperature_c": "37.2",
        "spo2": "92",
        "systolic_bp": "155",
        "arrival_mode": "Ambulance",
    },
    {
        "patient_id": "SRH-001",
        "age": "58",
        "gender": "M",
        "symptoms": "Chest Pain, Sweating",
        "heart_rate": "112",
        "temperature_c": "37.2",
        "spo2": "92",
        "systolic_bp": "155",
        "arrival_mode": "Ambulance",
    },
    {
        "patient_id": "SRH-002",
        "age": "invalid_age",
        "gender": "F",
        "symptoms": "",
        "heart_rate": "84",
        "temperature_c": "38.4",
        "spo2": "97",
        "systolic_bp": "118",
        "arrival_mode": "Walk-in",
    },
    {
        "patient_id": "SRH-003",
        "age": "34.0",
        "gender": "F",
        "symptoms": "  Fever ,  Cough ",
        "heart_rate": "92",
        "temperature_c": "38.9",
        "spo2": "96",
        "systolic_bp": "122",
        "arrival_mode": "Walk-in",
    },
]


def main() -> None:
    output_path = Path("cleaned_intake.csv")
    input_path = next((p for p in _CANDIDATE_INPUTS if p.exists()), None)

    if input_path is not None:
        cleaned_df = run_cleaning_pipeline(input_path, output_path)
    else:
        cleaned_df = clean_dataframe(pd.DataFrame(_FALLBACK_SAMPLE))
        save_cleaned_data(cleaned_df, output_path)

    print(f"PY-0002-W5-02: Cleaned {len(cleaned_df)} records -> {output_path}")


if __name__ == "__main__":
    main()
