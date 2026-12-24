# Model Comparison and Feature Importance

## Objective

Compare optimized Gradient Boosting against a Random Forest baseline for binary triage classification.

## Methodology

- Stratified 80:20 training-validation split.
- Random state: 42.
- Five-fold stratified cross-validation.
- Identical preprocessing for both models.
- Positive class: urgent patient (1).
- Gradient Boosting parameters from Task 02.
- Random Forest with 100 estimators.

## Gradient Boosting Parameters

- classifier__learning_rate: 0.1
- classifier__max_depth: 2
- classifier__n_estimators: 150

## Performance Comparison

| Model | CV F1 | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.9240 | 0.9130 | 0.9138 | 0.9120 | 0.9129 |
| Random Forest | 0.9151 | 0.9070 | 0.9145 | 0.8980 | 0.9062 |

## Best Observed Validation Performance

- Model: Gradient Boosting
- Validation F1: 0.9129

## Feature Importance

### Gradient Boosting

| Feature | Importance |
|---|---:|
| numerical__heart_rate | 0.5629 |
| numerical__spo2 | 0.1726 |
| numerical__age | 0.1400 |
| numerical__pain_level | 0.1230 |
| numerical__systolic_bp | 0.0007 |

### Random Forest

| Feature | Importance |
|---|---:|
| numerical__heart_rate | 0.4167 |
| numerical__spo2 | 0.1339 |
| numerical__age | 0.1334 |
| numerical__pain_level | 0.0993 |
| numerical__systolic_bp | 0.0457 |

![Feature Importance](feature_importance.png)

## Limitations

- Experiments use synthetic development data.
- Results do not establish clinical reliability.
- Impurity-based importance may favor continuous or high-cardinality features.
- Importance does not establish causation.
- One-hot encoded categories are reported separately.
- Gradient Boosting was tuned, while Random Forest is an untuned baseline.
- Validation data was reused from previous tasks; independent final testing is required.
- Gradient Boosting CV scores may be optimistic because hyperparameters were selected using the same folds.

## Conclusion

Gradient Boosting achieved the highest observed validation F1-score in this experiment. Further evaluation on approved clinical data is required.