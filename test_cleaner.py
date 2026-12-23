"""Unit and integration tests for data_service.cleaner (TDD suite)."""

from pathlib import Path
import pandas as pd
import pytest

from data_service.cleaner import (
    cast_types,
    clean_dataframe,
    handle_missing_values,
    normalize_symptoms,
    parse_age,
    remove_duplicates,
    run_cleaning_pipeline,
)


class TestParseAge:
    def test_valid_integer_and_string_ages(self):
        assert parse_age(34) == 34
        assert parse_age("45") == 45
        assert parse_age(" 62.0 ") == 62

    def test_invalid_age_conversion_returns_none(self):
        assert parse_age("abc") is None
        assert parse_age("unknown") is None
        assert parse_age("") is None
        assert parse_age(None) is None
        assert parse_age(float("nan")) is None

    def test_out_of_range_age_returns_none(self):
        assert parse_age(-5) is None
        assert parse_age(150) is None


class TestNormalizeSymptoms:
    def test_empty_and_missing_symptoms_return_unspecified(self):
        assert normalize_symptoms("") == "unspecified"
        assert normalize_symptoms("   ") == "unspecified"
        assert normalize_symptoms(None) == "unspecified"
        assert normalize_symptoms(float("nan")) == "unspecified"
        assert normalize_symptoms("N/A") == "unspecified"

    def test_normalizes_whitespace_and_case(self):
        assert normalize_symptoms("  Fever ,  Cough  ") == "fever, cough"
        assert normalize_symptoms("CHEST PAIN") == "chest pain"


class TestModularCleaningSteps:
    def test_remove_duplicates_by_patient_id(self):
        df = pd.DataFrame(
            [
                {"patient_id": "P001", "age": "30", "symptoms": "fever"},
                {"patient_id": "P001", "age": "30", "symptoms": "fever"},
                {"patient_id": "P002", "age": "45", "symptoms": "cough"},
            ]
        )
        deduped = remove_duplicates(df)
        assert len(deduped) == 2
        assert list(deduped["patient_id"]) == ["P001", "P002"]

    def test_cast_types_handles_invalid_age_and_numeric_vitals(self):
        df = pd.DataFrame(
            [
                {
                    "patient_id": "P001",
                    "age": "invalid_age",
                    "heart_rate": "88",
                    "temperature_c": "38.2",
                    "spo2": "96",
                    "symptoms": "fever",
                },
                {
                    "patient_id": "P002",
                    "age": "52",
                    "heart_rate": "bad",
                    "temperature_c": "37.0",
                    "spo2": "99",
                    "symptoms": "cough",
                },
            ]
        )
        casted = cast_types(df)
        assert pd.isna(casted.loc[0, "age"])
        assert casted.loc[1, "age"] == 52
        assert casted.loc[0, "heart_rate"] == 88.0
        assert pd.isna(casted.loc[1, "heart_rate"])
        assert casted.loc[0, "temperature_c"] == 38.2

    def test_handle_missing_values_fills_empty_symptoms_and_imputes_age(self):
        df = pd.DataFrame(
            [
                {"patient_id": "P001", "age": 40, "symptoms": ""},
                {"patient_id": "P002", "age": pd.NA, "symptoms": None},
                {"patient_id": "P003", "age": 60, "symptoms": "  "},
                {"patient_id": None, "age": 25, "symptoms": "fever"},
            ]
        )
        df["age"] = df["age"].astype("Int64")
        cleaned = handle_missing_values(df)
        assert len(cleaned) == 3
        assert list(cleaned["symptoms"]) == ["unspecified", "unspecified", "unspecified"]
        # Median of [40, 60] is 50
        assert cleaned.loc[cleaned["patient_id"] == "P002", "age"].iloc[0] == 50


class TestEndToEndPipeline:
    def test_run_cleaning_pipeline_creates_valid_cleaned_intake_csv(self, tmp_path: Path):
        raw_csv = tmp_path / "raw_intake.csv"
        out_csv = tmp_path / "cleaned_intake.csv"

        raw_csv.write_text(
            "patient_id,age,gender,symptoms,heart_rate,temperature_c,spo2,arrival_mode\n"
            "P101,45,F,Chest Pain,102,37.4,94,Ambulance\n"
            "P101,45,F,Chest Pain,102,37.4,94,Ambulance\n"
            "P102,not_a_number,M,,84,38.5,98,Walk-in\n"
            "P103,65,M,  Shortness of breath ,115,37.1,89,Ambulance\n"
            ",30,F,Fever,90,38.0,97,Walk-in\n",
            encoding="utf-8",
        )

        result_df = run_cleaning_pipeline(raw_csv, out_csv)

        assert out_csv.exists()
        saved_df = pd.read_csv(out_csv)
        assert len(saved_df) == 3
        assert len(result_df) == 3
        assert list(saved_df["patient_id"]) == ["P101", "P102", "P103"]
        # Empty symptoms handled
        assert saved_df.loc[saved_df["patient_id"] == "P102", "symptoms"].iloc[0] == "unspecified"
        # Invalid age imputed with median of valid ages (45, 65 -> 55)
        assert saved_df.loc[saved_df["patient_id"] == "P102", "age"].iloc[0] == 55
        # Correct integer/float types in output
        assert pd.api.types.is_integer_dtype(saved_df["age"])
        assert pd.api.types.is_numeric_dtype(saved_df["temperature_c"])
