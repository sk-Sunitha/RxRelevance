# Model Evaluation: Relevance Classifier

**IMPORTANT: trained on fully synthetic data with system-defined
labels (see generate_relevance_training_data.py docstring). This
is a demonstration of the technical approach, not a clinically
validated model.**

## Classification Report (test set, n=100)

```
              precision    recall  f1-score   support

           0       0.73      0.75      0.74        60
           1       0.61      0.57      0.59        40

    accuracy                           0.68       100
   macro avg       0.67      0.66      0.66       100
weighted avg       0.68      0.68      0.68       100

```

## Sanity Checks (does the model behave sensibly?)

- [x] severity_score should INCREASE relevance
- [x] prior_tolerated_long_term should DECREASE relevance

## Learned Coefficients

- `severity_score`: +1.478
- `prior_tolerated_long_term`: -0.976
- `concurrent_days`: -0.609
- `patient_age`: +0.089
