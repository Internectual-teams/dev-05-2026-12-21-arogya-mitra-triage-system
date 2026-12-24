
import pytest

from ml_service.schema import validate_input
from ml_service.train import FEATURES


@pytest.fixture
def sample_patient():

    return {
        "age": 45,
        "gender": "Male",
        "temperature": 38.2,
        "heart_rate": 105,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "spo2": 96,
        "respiratory_rate": 20,
        "pain_level": 5,
        "symptom": "Fever",
        "chronic_condition": 0
    }


def test_valid_input(sample_patient):

    result = validate_input(sample_patient)

    assert result.shape == (1, 11)
    assert result.columns.tolist() == FEATURES


def test_missing_feature(sample_patient):

    del sample_patient["age"]

    with pytest.raises(ValueError):
        validate_input(sample_patient)


def test_invalid_numerical_type(sample_patient):

    sample_patient["age"] = "invalid"

    with pytest.raises(TypeError):
        validate_input(sample_patient)


def test_invalid_categorical_type(sample_patient):

    sample_patient["symptom"] = 123

    with pytest.raises(TypeError):
        validate_input(sample_patient)


def test_unexpected_feature(sample_patient):

    sample_patient["unknown_column"] = 100

    with pytest.raises(ValueError):
        validate_input(sample_patient)


def test_invalid_input_format():

    with pytest.raises(TypeError):
        validate_input([])
