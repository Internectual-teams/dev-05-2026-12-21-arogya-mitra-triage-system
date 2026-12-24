
import logging
import math
from functools import lru_cache
from pathlib import Path

import joblib

from ml_service.schema import validate_input
from ml_service.train import (
    FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)


# Project paths
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "triage_model.pkl"

logger = logging.getLogger(__name__)


# Load the model only once
@lru_cache(maxsize=1)
def load_model():
    """Load the trusted trained model from disk."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "triage_model.pkl not found"
        )

    return joblib.load(MODEL_PATH)


def fallback_response(error):
    """Return a consistent response for invalid inputs."""

    return {
        "status": "fallback",
        "prediction": None,
        "urgency": "unknown",
        "confidence": None,
        "urgent_probability": None,
        "requires_manual_review": True,
        "error": error,
    }


def get_prediction(features_dict):
    """Predict patient urgency from a feature dictionary."""

    # 1. Check input format
    if not isinstance(features_dict, dict):
        return fallback_response(
            "Input must be a dictionary"
        )

    # 2. Check missing keys
    missing = [
        feature
        for feature in FEATURES
        if feature not in features_dict
    ]

    if missing:
        return fallback_response(
            "Missing required features: "
            + ", ".join(missing)
        )

    # 3. Check unexpected keys
    unexpected = [
        key
        for key in features_dict
        if key not in FEATURES
    ]

    if unexpected:
        return fallback_response(
            "Unexpected features: "
            + ", ".join(map(str, unexpected))
        )

    # 4. Validate numerical features
    for feature in NUMERICAL_FEATURES:

        value = features_dict[feature]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            return fallback_response(
                f"{feature} must be numerical"
            )

        if not math.isfinite(value):
            return fallback_response(
                f"{feature} must be finite"
            )

    # 5. Validate categorical features
    for feature in CATEGORICAL_FEATURES:

        value = features_dict[feature]

        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            return fallback_response(
                f"{feature} must be a non-empty string"
            )

    # 6. Reuse existing schema validation
    try:
        input_df = validate_input(features_dict)

    except (ValueError, TypeError, KeyError) as error:
        return fallback_response(str(error))

    # 7. Load trained model
    try:
        model = load_model()

    except FileNotFoundError:
        return fallback_response(
            "Trained model file not found"
        )

    except Exception:
        logger.exception("Model loading failed")

        return fallback_response(
            "Unable to load trained model"
        )

    # 8. Generate prediction
    try:
        classes = list(model.classes_)

        if set(classes) != {0, 1}:
            return fallback_response(
                "Unsupported model classes"
            )

        raw_prediction = model.predict(input_df)[0]

        if raw_prediction not in classes:
            return fallback_response(
                "Unexpected model prediction"
            )

        prediction = int(raw_prediction)

        probabilities = model.predict_proba(
            input_df
        )[0]

        confidence = float(
            probabilities[classes.index(prediction)]
        )

        urgent_probability = float(
            probabilities[classes.index(1)]
        )

        if not all(
            math.isfinite(float(p)) and 0 <= p <= 1
            for p in probabilities
        ):
            return fallback_response(
                "Invalid model probabilities"
            )

        urgency = (
            "urgent"
            if prediction == 1
            else "non_urgent"
        )

        # 9. Return structured response
        return {
            "status": "success",
            "prediction": prediction,
            "urgency": urgency,
            "confidence": round(confidence, 4),
            "urgent_probability": round(
                urgent_probability, 4
            ),
            "requires_manual_review": True,
            "error": None,
        }

    except Exception:
        logger.exception("Prediction failed")

        return fallback_response(
            "Prediction could not be completed"
        )


# Local demonstration
if __name__ == "__main__":

    import json

    sample_input = {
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

    result = get_prediction(sample_input)

    print(json.dumps(result, indent=4))
