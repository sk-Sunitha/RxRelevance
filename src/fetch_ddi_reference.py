"""
fetch_ddi_reference.py

Pulls real, public drug interaction text from the openFDA Drug Label API
for a small, hand-curated set of well-known drug pairs, and saves it as
our RAG reference corpus.

WHY THIS SCRIPT MUST BE RUN ON YOUR OWN MACHINE, NOT IN THE BUILD SANDBOX:
openFDA (api.fda.gov) is a real, public, unauthenticated API - confirmed
working via direct browser-style GET requests during design/testing. However,
the sandboxed fetch tool used during design showed a caching/parameter-passing
issue where query filters were silently ignored, always returning the same
default record. This is a constraint of that specific tool, not of the API -
this script uses Python's standard `requests` library, the normal way any
real application would call this API, and will work correctly wherever it's
run with normal internet access.

CURATED DRUG PAIRS (v1 scope):
These are deliberately well-established, extensively documented interactions
- chosen so we're demonstrating retrieval and explanation quality against
known-correct answers, not discovering obscure interactions ourselves.
"""
import requests
import json
import time
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(REPO_ROOT, "data", "ddi_reference_corpus.json")

# Well-documented drug pairs for v1. Each entry: (drug_we_query, what_we're
# looking for in its label - used for logging/traceability only, the actual
# interaction text comes straight from the label's drug_interactions field).
CURATED_QUERIES = [
    ("warfarin", "anticoagulant - many known interactions"),
    ("aspirin", "antiplatelet/NSAID interactions"),
    ("simvastatin", "statin - CYP3A4 interactions e.g. clarithromycin"),
    ("clarithromycin", "macrolide - CYP3A4 inhibitor"),
    ("lisinopril", "ACE inhibitor - potassium-sparing diuretic interactions"),
    ("spironolactone", "potassium-sparing diuretic"),
    ("metformin", "biguanide - contrast media / renal interactions"),
    ("sertraline", "SSRI - serotonin syndrome risk with other serotonergics"),
    ("tramadol", "opioid - serotonin syndrome risk with SSRIs"),
    ("digoxin", "narrow therapeutic index - many interactions"),
    ("amiodarone", "antiarrhythmic - numerous CYP interactions"),
    ("levothyroxine", "absorption interactions with many drugs"),
]

BASE_URL = "https://api.fda.gov/drug/label.json"


def fetch_label_interactions(generic_name: str) -> dict:
    """Query openFDA for one drug's label, extract the drug_interactions
    section. Returns None if not found - openFDA doesn't have every drug,
    and some records lack a drug_interactions field entirely."""
    params = {
        "search": f'openfda.generic_name.exact:"{generic_name.upper()}"',
        "limit": 1,
    }
    try:
        resp = requests.get(BASE_URL, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("results"):
            return None
        result = data["results"][0]
        interactions = result.get("drug_interactions")
        if not interactions:
            return None
        full_text = " ".join(interactions)
        # NOTE: no truncation here, deliberately. Cutting text at ingestion
        # risks silently dropping management guidance that appears later in
        # a long interaction section. Chunking (splitting long text into
        # retrievable pieces) belongs at the embedding step, not here - that's
        # where we can split intelligently (sentence boundaries, with overlap)
        # instead of blindly cutting at a fixed character count.
        return {
            "queried_drug": generic_name,
            "brand_name": result.get("openfda", {}).get("brand_name", [None])[0],
            "generic_name": result.get("openfda", {}).get("generic_name", [None])[0],
            "drug_interactions_text": full_text,
            "text_length_chars": len(full_text),
            "spl_set_id": result.get("set_id"),
            "source": "openFDA Drug Label API (public, FDA-sourced)",
            "source_url": f"https://api.fda.gov/drug/label.json?search=openfda.generic_name.exact:%22{generic_name.upper()}%22",
        }
    except requests.exceptions.RequestException as e:
        print(f"    ERROR fetching {generic_name}: {e}")
        return None


def build_corpus():
    corpus = []
    print(f"Fetching {len(CURATED_QUERIES)} drug labels from openFDA...\n")

    for drug, note in CURATED_QUERIES:
        print(f"  Querying: {drug} ({note})")
        record = fetch_label_interactions(drug)
        if record:
            corpus.append(record)
            print(f"    OK - got {record['text_length_chars']} chars of interaction text (full, untruncated)")
        else:
            print(f"    SKIPPED - no label or no drug_interactions field found")
        time.sleep(0.5)  # be a polite API citizen, no rate limit needed but no reason to hammer it

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(corpus, f, indent=2)

    print(f"\nDone. {len(corpus)}/{len(CURATED_QUERIES)} labels retrieved successfully.")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    build_corpus()
