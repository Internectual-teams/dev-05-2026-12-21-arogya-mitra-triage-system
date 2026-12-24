
from pathlib import Path

import pandas as pd
import joblib

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.metrics import (
    f1_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data_service" / "cleaned_intake.csv"

MODEL_PATH = BASE_DIR / "triage_model.pkl"


NUMERICAL_FEATURES = [
    "age",
    "temperature",
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "spo2",
    "respiratory_rate",
    "pain_level",
    "chronic_condition"
]

CATEGORICAL_FEATURES = [
    "gender",
    "symptom"
]

FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def build_pipeline():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numerical",
            numerical_pipeline,
            NUMERICAL_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    classifier = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    return pipeline


def train_model():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Separate features and target
    X = df[FEATURES]
    y = df["urgency"]

    # Hold out validation data
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    pipeline = build_pipeline()

    # Stratified 5-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print("Cross-validation F1 scores:", cv_scores)
    print("Mean CV F1:", cv_scores.mean())

    # Train final baseline model
    pipeline.fit(X_train, y_train)

    # Validation prediction
    y_pred = pipeline.predict(X_val)

    # Model evaluation
    score = f1_score(y_val, y_pred)

    print(f"\nValidation F1-score: {score:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    # Serialize entire pipeline
    joblib.dump(pipeline, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)

    if score > 0.75:
        print("F1-score requirement satisfied on this dataset.")
    else:
        print("F1-score requirement not satisfied.")

    return pipeline


if __name__ == "__main__":
    train_model()
