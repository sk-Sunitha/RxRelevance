"""
generate_incoming_alerts.py

Generates a small batch of synthetic "live" DDI alerts to run through the
full pipeline - distinct from the training data used to fit the classifier,
so we're testing on genuinely unseen records, not the same data the model
was trained on.
"""
import numpy as np
import pandas as pd
import os
import uuid

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(REPO_ROOT, "data", "incoming_alerts.csv")

RNG = np.random.default_rng(seed=99)  # different seed from training data - genuinely unseen

SEVERITY_LEVELS = {"Contraindicated": 3, "Use With Caution": 2, "No Dose Adjustment": 1}

DRUG_PAIRS = [
    ("clarithromycin", "simvastatin", "Contraindicated"),
    ("clarithromycin", "digoxin", "Use With Caution"),
    ("warfarin", "aspirin", "Use With Caution"),
    ("clarithromycin", "omeprazole", "No Dose Adjustment"),
]


def generate(n_alerts=8):
    rows = []
    for _ in range(n_alerts):
        drug_a, drug_b, severity_label = DRUG_PAIRS[RNG.integers(0, len(DRUG_PAIRS))]
        rows.append({
            "alert_id": f"ALERT-{uuid.uuid4().hex[:8].upper()}",
            "drug_a": drug_a,
            "drug_b": drug_b,
            "severity_label": severity_label,
            "severity_score": SEVERITY_LEVELS[severity_label],
            "patient_age": int(RNG.integers(25, 85)),
            "concurrent_days": int(RNG.integers(1, 400)),
            "prior_tolerated_long_term": int(RNG.random() < 0.35),
        })

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Generated {len(df)} incoming alerts -> {OUTPUT_PATH}")
    return df


if __name__ == "__main__":
    generate()
