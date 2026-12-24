
import pandas as pd

from ml_service.train import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES
)


def validate_input(data):

    if not isinstance(data, dict):
        raise TypeError("Input must be a dictionary")

    missing = set(FEATURES) - set(data)

    if missing:
        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    unexpected = set(data) - set(FEATURES)

    if unexpected:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected)}"
        )

    for feature in NUMERICAL_FEATURES:

        if type(data[feature]) not in (int, float):
            raise TypeError(
                f"{feature} must be numerical"
            )

    for feature in CATEGORICAL_FEATURES:

        if not isinstance(data[feature], str):
            raise TypeError(
                f"{feature} must be a string"
            )

    return pd.DataFrame([data], columns=FEATURES)
