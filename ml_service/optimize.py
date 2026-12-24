
import json
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from ml_service.train import build_pipeline, FEATURES


# File paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data_service" / "cleaned_intake.csv"

MODEL_PATH = BASE_DIR / "triage_model.pkl"

LOG_PATH = BASE_DIR / "tuning_log.json"

COMPARISON_PATH = BASE_DIR / "model_comparison.csv"


def evaluate_model(model, X_val, y_val):

    y_pred = model.predict(X_val)

    return {
        "accuracy": float(
            accuracy_score(y_val, y_pred)
        ),
        "precision": float(
            precision_score(y_val, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_val, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_val, y_pred, zero_division=0)
        )
    }


def optimize_model():

    # Step 1: Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["urgency"]

    # Step 2: Split dataset
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    # Step 3: Cross-validation strategy
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Step 4: Default model
    print("Training default model...")

    default_model = build_pipeline()

    default_cv_scores = cross_val_score(
        default_model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    default_model.fit(X_train, y_train)

    default_metrics = evaluate_model(
        default_model,
        X_val,
        y_val
    )

    # Step 5: Hyperparameter grid
    param_grid = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__max_depth": [2, 3, 4]
    }

    # Step 6: Initialize GridSearchCV
    grid_search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        refit=True,
        error_score="raise",
        return_train_score=True
    )

    # Step 7: Find best parameters
    print("\nStarting GridSearchCV...")

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    best_params = grid_search.best_params_

    best_cv_score = float(grid_search.best_score_)

    # Step 8: Evaluate tuned model
    tuned_metrics = evaluate_model(
        best_model,
        X_val,
        y_val
    )

    # Step 9: Generate comparison table
    comparison = pd.DataFrame([
        {
            "model": "Default Gradient Boosting",
            "cv_f1": float(default_cv_scores.mean()),
            **default_metrics
        },
        {
            "model": "Tuned Gradient Boosting",
            "cv_f1": best_cv_score,
            **tuned_metrics
        }
    ])

    comparison.to_csv(
        COMPARISON_PATH,
        index=False
    )

    # Step 10: Track all experiments
    results = grid_search.cv_results_

    experiments = []

    for i, params in enumerate(results["params"]):

        experiments.append({
            "experiment_id": i + 1,
            "parameters": params,
            "mean_train_f1": float(
                results["mean_train_score"][i]
            ),
            "mean_cv_f1": float(
                results["mean_test_score"][i]
            ),
            "std_cv_f1": float(
                results["std_test_score"][i]
            ),
            "rank": int(
                results["rank_test_score"][i]
            ),
            "mean_fit_time_seconds": float(
                results["mean_fit_time"][i]
            )
        })

    # Step 11: Create tuning log
    tuning_log = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "algorithm": "GradientBoostingClassifier",

        "search_method": "GridSearchCV",

        "scoring_metric": "f1",

        "cv_folds": 5,

        "total_experiments": len(experiments),

        "parameter_grid": param_grid,

        "best_parameters": best_params,

        "best_cv_f1": best_cv_score,

        "default_cv_f1": float(
            default_cv_scores.mean()
        ),

        "default_validation_metrics": default_metrics,

        "tuned_validation_metrics": tuned_metrics,

        "validation_f1_change": (
            tuned_metrics["f1_score"]
            - default_metrics["f1_score"]
        ),

        "experiments": experiments
    }

    # Step 12: Save tuning log
    with open(LOG_PATH, "w", encoding="utf-8") as file:

        json.dump(
            tuning_log,
            file,
            indent=4,
            allow_nan=False
        )

    # Step 13: Save best model
    joblib.dump(best_model, MODEL_PATH)

    # Step 14: Display results
    print("\nBest Parameters:")
    print(best_params)

    print(f"\nBest CV F1-score: {best_cv_score:.4f}")

    print("\nModel Comparison:")
    print(comparison.to_string(index=False))

    print("\nFiles generated:")
    print("Model:", MODEL_PATH)
    print("Tuning log:", LOG_PATH)
    print("Comparison:", COMPARISON_PATH)

    return best_model


if __name__ == "__main__":
    optimize_model()
