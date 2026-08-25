"""
train_relevance_classifier.py

Trains a classifier to predict whether a fired DDI alert is likely relevant
(worth a pharmacist's attention) vs. likely boilerplate, using the synthetic
training data from generate_relevance_training_data.py.

MODEL CHOICE: Logistic Regression, deliberately - not a deep model. With
~400 synthetic records and 4 features, a complex model would be both
unnecessary and would overfit trivially. Logistic regression also has the
advantage of being INTERPRETABLE - we can inspect the learned coefficients
and confirm the model is picking up on genuinely sensible relationships
(e.g., severity should have a positive weight), which matters for an
explainability-focused project like this one.
"""
import pandas as pd
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(REPO_ROOT, "data", "relevance_training_data.csv")
MODEL_PATH = os.path.join(REPO_ROOT, "data", "relevance_classifier.joblib")
SCALER_PATH = os.path.join(REPO_ROOT, "data", "relevance_scaler.joblib")
REPORT_PATH = os.path.join(REPO_ROOT, "docs", "MODEL_EVAL.md")

FEATURES = ["severity_score", "patient_age", "concurrent_days", "prior_tolerated_long_term"]
TARGET = "relevant"


def train():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    report = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Interpretability check - do the learned coefficients make clinical sense?
    coefficients = dict(zip(FEATURES, model.coef_[0]))

    print("=== Classification Report (test set) ===")
    print(report_text)
    print("\n=== Confusion Matrix ===")
    print(f"                Predicted: Not Relevant  Predicted: Relevant")
    print(f"Actual: Not Relevant    {cm[0][0]:>15}  {cm[0][1]:>18}")
    print(f"Actual: Relevant        {cm[1][0]:>15}  {cm[1][1]:>18}")
    print("\n=== Learned Feature Coefficients (interpretability check) ===")
    for feature, coef in sorted(coefficients.items(), key=lambda x: -abs(x[1])):
        direction = "increases" if coef > 0 else "decreases"
        print(f"  {feature}: {coef:+.3f}  ({direction} predicted relevance)")

    # Sanity check the coefficients make sense before saving anything
    sanity_checks = {
        "severity_score should INCREASE relevance": coefficients["severity_score"] > 0,
        "prior_tolerated_long_term should DECREASE relevance": coefficients["prior_tolerated_long_term"] < 0,
    }
    print("\n=== Sanity Checks ===")
    all_passed = True
    for check, passed in sanity_checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check}")
        all_passed = all_passed and passed

    if not all_passed:
        print("\n  WARNING: model learned a relationship that doesn't match")
        print("  clinical intuition. Do not use this model until investigated.")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(REPORT_PATH, "w") as f:
        f.write("# Model Evaluation: Relevance Classifier\n\n")
        f.write("**IMPORTANT: trained on fully synthetic data with system-defined\n")
        f.write("labels (see generate_relevance_training_data.py docstring). This\n")
        f.write("is a demonstration of the technical approach, not a clinically\n")
        f.write("validated model.**\n\n")
        f.write(f"## Classification Report (test set, n={len(y_test)})\n\n```\n{report_text}\n```\n\n")
        f.write("## Sanity Checks (does the model behave sensibly?)\n\n")
        for check, passed in sanity_checks.items():
            f.write(f"- [{'x' if passed else ' '}] {check}\n")
        f.write("\n## Learned Coefficients\n\n")
        for feature, coef in sorted(coefficients.items(), key=lambda x: -abs(x[1])):
            f.write(f"- `{feature}`: {coef:+.3f}\n")

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Evaluation report saved to: {REPORT_PATH}")

    return model, scaler, all_passed


if __name__ == "__main__":
    train()
