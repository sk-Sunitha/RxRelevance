"""
generate_relevance_training_data.py

Generates synthetic patient/drug-pair records with a "relevance" label, to
train a classifier predicting whether a fired DDI alert is likely to be
clinically actionable vs. likely boilerplate/low-value.

CRITICAL, STATED HONESTLY: the labels here are SYSTEM-DECIDED (a rule we
define below), NOT real clinical outcomes or real pharmacist override data
- that data doesn't exist publicly and isn't something we have access to.
This is a deliberate, disclosed design choice (see docs/DESIGN.md Section
on ML classifier). The defense for this approach: published literature
(49-96% DUR alert override rates) and FDB's validated 70% alert-volume
reduction establish that this CLASS of problem is real and solvable: this
project demonstrates the technical approach (train a relevance classifier,
use it to prioritize alerts), not a clinically-validated scoring model.
A real deployment would need real override/outcome data to train on - this
is explicitly out of scope here and stated as such wherever this model's
output is used downstream.

LABELING RULE (our own system decision, documented for full transparency):
A synthetic alert is labeled "relevant" (1) if it combines multiple real
risk-increasing factors; "boilerplate" (0) if it's a lower-risk combination.
This mirrors clinical reasoning in spirit (severity + lack of prior
tolerance + short concurrent history = worth a second look) but is NOT
derived from real patient outcomes.
"""
import numpy as np
import pandas as pd
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(REPO_ROOT, "data", "relevance_training_data.csv")

RNG = np.random.default_rng(seed=42)

# Severity categories, matching the real categories we observed directly in
# openFDA's clarithromycin interaction table (Section 3 data) - not invented.
SEVERITY_LEVELS = {
    "Contraindicated": 3,
    "Use With Caution": 2,
    "No Dose Adjustment": 1,
}

DRUG_PAIRS = [
    ("clarithromycin", "simvastatin", "Contraindicated"),
    ("clarithromycin", "digoxin", "Use With Caution"),
    ("clarithromycin", "warfarin", "Use With Caution"),
    ("clarithromycin", "omeprazole", "No Dose Adjustment"),
    ("warfarin", "aspirin", "Use With Caution"),
    ("simvastatin", "amlodipine", "Use With Caution"),
    ("lisinopril", "spironolactone", "Use With Caution"),
    ("sertraline", "tramadol", "Use With Caution"),
]


def generate(n_records=400):
    rows = []
    for _ in range(n_records):
        drug_a, drug_b, severity_label = DRUG_PAIRS[RNG.integers(0, len(DRUG_PAIRS))]
        severity_score = SEVERITY_LEVELS[severity_label]

        patient_age = int(RNG.integers(25, 85))
        concurrent_days = int(RNG.integers(1, 400))
        # Has this specific patient been on both drugs before, for a
        # meaningful stretch, without a documented issue? (synthetic signal,
        # mirrors the "prior override history" idea from our design doc)
        prior_tolerated_long_term = bool(RNG.random() < 0.35)

        # LABELING RULE (system-decided, stated above): higher severity +
        # NOT previously tolerated + short concurrent history = relevant.
        # This is our own synthetic heuristic, not a clinical ground truth.
        relevance_score = (
            severity_score * 2
            - (2 if prior_tolerated_long_term and concurrent_days > 90 else 0)
            + (1 if concurrent_days < 14 else 0)  # newly co-prescribed = more worth flagging
            + RNG.normal(0, 0.7)  # noise, so the boundary isn't perfectly clean
        )
        label = 1 if relevance_score >= 4 else 0

        rows.append({
            "drug_a": drug_a,
            "drug_b": drug_b,
            "severity_label": severity_label,
            "severity_score": severity_score,
            "patient_age": patient_age,
            "concurrent_days": concurrent_days,
            "prior_tolerated_long_term": int(prior_tolerated_long_term),
            "relevant": label,
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} synthetic training records -> {OUTPUT_PATH}")
    print(f"\nLabel distribution:\n{df['relevant'].value_counts()}")
    return df


if __name__ == "__main__":
    generate()
