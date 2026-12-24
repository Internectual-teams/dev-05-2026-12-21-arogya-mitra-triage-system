
import json
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from ml_service.train import build_pipeline, FEATURES


# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data_service" / "cleaned_intake.csv"
TUNING_PATH = ROOT / "tuning_log.json"
COMPARISON_PATH = ROOT / "baseline_comparison.csv"
IMPORTANCE_PATH = ROOT / "feature_importance.csv"
PLOT_PATH = ROOT / "feature_importance.png"
REPORT_PATH = ROOT / "summary_report.md"


def evaluate_model(name, model, X_train, X_val, y_train, y_val):
    """Train and evaluate a classifier."""

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    return {
        "model": name,
        "cv_f1": cv_scores.mean(),
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
    }


def extract_importance(model, model_name):
    """Extract importance with transformed feature names."""

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "model": model_name,
        "feature": feature_names,
        "importance": importances,
    })

    return importance_df.sort_values(
        "importance",
        ascending=False,
    ).reset_index(drop=True)


def plot_importance(importance_df):
    """Visualize the top ten features of each model."""

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 7)
    )

    model_names = [
        "Gradient Boosting",
        "Random Forest",
    ]

    for ax, name in zip(axes, model_names):

        top_features = (
            importance_df[
                importance_df["model"] == name
            ]
            .nlargest(10, "importance")
            .sort_values("importance")
        )

        ax.barh(
            top_features["feature"],
            top_features["importance"],
        )

        ax.set_title(name)
        ax.set_xlabel("Impurity-based importance")
        ax.grid(axis="x", alpha=0.2)

    fig.suptitle("Triage Model Feature Importance")
    fig.tight_layout()

    fig.savefig(
        PLOT_PATH,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


def generate_report(comparison_df, importance_df, best_params):
    """Generate a Markdown summary report."""

    best_model = comparison_df.loc[
        comparison_df["f1"].idxmax()
    ]

    lines = [
        "# Model Comparison and Feature Importance",
        "",
        "## Objective",
        "",
        "Compare optimized Gradient Boosting against "
        "a Random Forest baseline for binary triage classification.",
        "",
        "## Methodology",
        "",
        "- Stratified 80:20 training-validation split.",
        "- Random state: 42.",
        "- Five-fold stratified cross-validation.",
        "- Identical preprocessing for both models.",
        "- Positive class: urgent patient (1).",
        "- Gradient Boosting parameters from Task 02.",
        "- Random Forest with 100 estimators.",
        "",
        "## Gradient Boosting Parameters",
        "",
    ]

    for key, value in best_params.items():
        lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## Performance Comparison",
        "",
        "| Model | CV F1 | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for _, row in comparison_df.iterrows():
        lines.append(
            f"| {row['model']} "
            f"| {row['cv_f1']:.4f} "
            f"| {row['accuracy']:.4f} "
            f"| {row['precision']:.4f} "
            f"| {row['recall']:.4f} "
            f"| {row['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## Best Observed Validation Performance",
        "",
        f"- Model: {best_model['model']}",
        f"- Validation F1: {best_model['f1']:.4f}",
        "",
        "## Feature Importance",
        "",
    ])

    for name in comparison_df["model"]:

        lines.extend([
            f"### {name}",
            "",
            "| Feature | Importance |",
            "|---|---:|",
        ])

        top_features = importance_df[
            importance_df["model"] == name
        ].nlargest(5, "importance")

        for _, row in top_features.iterrows():
            lines.append(
                f"| {row['feature']} "
                f"| {row['importance']:.4f} |"
            )

        lines.append("")

    lines.extend([
        "![Feature Importance](feature_importance.png)",
        "",
        "## Limitations",
        "",
        "- Experiments use synthetic development data.",
        "- Results do not establish clinical reliability.",
        "- Impurity-based importance may favor continuous "
        "or high-cardinality features.",
        "- Importance does not establish causation.",
        "- One-hot encoded categories are reported separately.",
        "- Gradient Boosting was tuned, while Random Forest "
        "is an untuned baseline.",
        "- Validation data was reused from previous tasks; "
        "independent final testing is required.",
        "- Gradient Boosting CV scores may be optimistic "
        "because hyperparameters were selected using the same folds.",
        "",
        "## Conclusion",
        "",
        f"{best_model['model']} achieved the highest observed "
        "validation F1-score in this experiment. Further "
        "evaluation on approved clinical data is required.",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["urgency"]

    # 2. Use the same split as previous tasks
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # 3. Load best parameters from Task 02
    with open(TUNING_PATH, encoding="utf-8") as file:
        tuning_log = json.load(file)

    best_params = tuning_log["best_parameters"]

    # 4. Build optimized Gradient Boosting
    gb_model = build_pipeline()
    gb_model.set_params(**best_params)

    # 5. Build Random Forest baseline
    rf_model = Pipeline([
        (
            "preprocessor",
            clone(gb_model.named_steps["preprocessor"]),
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=1,
            ),
        ),
    ])

    # 6. Train and evaluate both models
    models = {
        "Gradient Boosting": gb_model,
        "Random Forest": rf_model,
    }

    results = []
    importance_results = []

    for name, model in models.items():

        print(f"\nTraining {name}...")

        metrics = evaluate_model(
            name,
            model,
            X_train,
            X_val,
            y_train,
            y_val,
        )

        results.append(metrics)

        importance_results.append(
            extract_importance(model, name)
        )

    # 7. Save and print performance comparison
    comparison_df = pd.DataFrame(results)

    print("\n=== MODEL PERFORMANCE COMPARISON ===")

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    comparison_df.to_csv(
        COMPARISON_PATH,
        index=False,
    )

    # 8. Save and print feature importance
    importance_df = pd.concat(
        importance_results,
        ignore_index=True,
    )

    importance_df.to_csv(
        IMPORTANCE_PATH,
        index=False,
    )

    for name in models:

        print(f"\n=== {name.upper()} FEATURE IMPORTANCE ===")

        print(
            importance_df[
                importance_df["model"] == name
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

    # 9. Generate visualization
    plot_importance(importance_df)

    # 10. Generate summary report
    generate_report(
        comparison_df,
        importance_df,
        best_params,
    )

    print("\n=== GENERATED FILES ===")

    for path in [
        COMPARISON_PATH,
        IMPORTANCE_PATH,
        PLOT_PATH,
        REPORT_PATH,
    ]:
        print(path.name)


if __name__ == "__main__":
    main()
