
from unittest.mock import Mock

import numpy as np
import pytest

from ml_service import predict


@pytest.fixture
def mock_agent_input():
    """Representative agent input for local testing."""

    return {
        "age": 45,
        "gender": "Male",
        "temperature": 38.5,
        "heart_rate": 115,
        "systolic_bp": 110,
        "diastolic_bp": 75,
        "spo2": 92,
        "respiratory_rate": 24,
        "pain_level": 7,
        "symptom": "chest_pain",
        "chronic_condition": 1,
    }


@pytest.fixture
def mock_model(monkeypatch):

    model = Mock()

    model.classes_ = np.array([0, 1])

    model.predict.return_value = np.array([1])

    model.predict_proba.return_value = np.array(
        [[0.13, 0.87]]
    )

    monkeypatch.setattr(
        predict,
        "load_model",
        lambda: model,
    )

    return model


def test_valid_prediction(mock_agent_input, mock_model):

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "success"
    assert result["prediction"] == 1
    assert result["urgency"] == "urgent"
    assert result["confidence"] == 0.87
    assert result["urgent_probability"] == 0.87
    assert result["requires_manual_review"] is True
    assert result["error"] is None

    mock_model.predict.assert_called_once()


def test_missing_feature(mock_agent_input):

    del mock_agent_input["spo2"]

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"
    assert result["prediction"] is None
    assert "spo2" in result["error"]


def test_invalid_input_type():

    result = predict.get_prediction("invalid input")

    assert result["status"] == "fallback"
    assert result["requires_manual_review"] is True


def test_empty_dictionary():

    result = predict.get_prediction({})

    assert result["status"] == "fallback"
    assert result["prediction"] is None


def test_invalid_numerical_value(mock_agent_input):

    mock_agent_input["age"] = "forty"

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"


def test_null_value(mock_agent_input):

    mock_agent_input["heart_rate"] = None

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"


def test_nan_value(mock_agent_input):

    mock_agent_input["spo2"] = float("nan")

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"


def test_invalid_categorical_value(mock_agent_input):

    mock_agent_input["symptom"] = ""

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"


def test_unexpected_feature(mock_agent_input):

    mock_agent_input["unknown_feature"] = 100

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"


def test_missing_model(mock_agent_input, monkeypatch):

    def missing_model():
        raise FileNotFoundError("Model not found")

    monkeypatch.setattr(
        predict,
        "load_model",
        missing_model,
    )

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"
    assert result["prediction"] is None


def test_model_failure(mock_agent_input, mock_model):

    mock_model.predict.side_effect = RuntimeError(
        "Prediction failed"
    )

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "fallback"
    assert result["requires_manual_review"] is True


def test_non_urgent_prediction(
    mock_agent_input,
    mock_model,
):

    mock_model.predict.return_value = np.array([0])

    mock_model.predict_proba.return_value = np.array(
        [[0.90, 0.10]]
    )

    result = predict.get_prediction(mock_agent_input)

    assert result["status"] == "success"
    assert result["prediction"] == 0
    assert result["urgency"] == "non_urgent"
    assert result["confidence"] == 0.90
    assert result["urgent_probability"] == 0.10
    assert result["requires_manual_review"] is True
