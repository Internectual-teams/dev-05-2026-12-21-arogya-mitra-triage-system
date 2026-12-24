
from pathlib import Path

import numpy as np
import pandas as pd


def generate_dataset(n_samples=5000, seed=42):

    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "age": rng.integers(18, 90, n_samples),

        "gender": rng.choice(
            ["Male", "Female"], n_samples
        ),

        "temperature": np.round(
            rng.normal(37.5, 1.0, n_samples), 1
        ),

        "heart_rate": rng.integers(
            55, 150, n_samples
        ),

        "systolic_bp": rng.integers(
            80, 180, n_samples
        ),

        "diastolic_bp": rng.integers(
            50, 110, n_samples
        ),

        "spo2": rng.integers(
            85, 101, n_samples
        ),

        "respiratory_rate": rng.integers(
            12, 35, n_samples
        ),

        "pain_level": rng.integers(
            0, 11, n_samples
        ),

        "symptom": rng.choice(
            [
                "Fever",
                "Headache",
                "Cough",
                "Chest Pain",
                "Breathing Difficulty",
                "Abdominal Pain"
            ],
            n_samples
        ),

        "chronic_condition": rng.choice(
            [0, 1],
            n_samples,
            p=[0.7, 0.3]
        )
    })

    # Artificial statistical relationship
    # for testing ML code only.
    # NOT a clinical triage rule.

    signal = (
        0.04 * (df["age"] - 50)
        + 0.06 * (df["heart_rate"] - 100)
        - 0.20 * (df["spo2"] - 93)
        + 0.25 * df["pain_level"]
        + rng.normal(0, 0.5, n_samples)
    )

    df["urgency"] = (
        signal > signal.median()
    ).astype(int)

    return df


if __name__ == "__main__":

    df = generate_dataset()

    output_path = (
        Path(__file__).resolve().parent.parent
        / "data_service"
        / "cleaned_intake.csv"
    )

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Prevent overwriting a teammate's dataset.
    if output_path.exists():
        raise FileExistsError(
            f"Dataset already exists: {output_path}"
        )

    df.to_csv(output_path, index=False)

    print("Synthetic dataset generated successfully!")
    print("File:", output_path)
    print("Shape:", df.shape)
    print("\nTarget distribution:")
    print(df["urgency"].value_counts())
    print("\nSample records:")
    print(df.head())
