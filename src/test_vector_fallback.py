"""
test_vector_fallback.py

The main pipeline run so far only ever hit the EXACT-MATCH retrieval path -
we never actually saw the vector fallback trigger with a real LLM
explanation. This script forces that test directly: it checks several drug
pairs against your real exact-match lookup table, finds ones that AREN'T
in it (so retrieval must fall back to vector search), and runs the full
explanation pipeline on the first one found - giving you a genuine,
real example of the RAG fallback path working end to end, not just the
easier exact-match path.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from observability import log_run
from run_pipeline import retrieve_evidence, call_llm, EXPLANATION_PROMPT

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOKUP_PATH = os.path.join(REPO_ROOT, "data", "exact_match_lookup.json")
CHROMA_DIR = os.path.join(REPO_ROOT, "data", "chroma_db")

# Candidate pairs deliberately NOT expected to be directly co-mentioned in
# either drug's own label - good candidates to force the fallback path.
CANDIDATE_PAIRS = [
    ("digoxin", "simvastatin"),
    ("digoxin", "omeprazole"),
    ("sertraline", "spironolactone"),
    ("metformin", "digoxin"),
]


def main():
    with open(LOOKUP_PATH) as f:
        lookup = json.load(f)

    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection("ddi_chunks")

    print("Checking candidate pairs against the exact-match lookup table...\n")

    fallback_pair = None
    for drug_a, drug_b in CANDIDATE_PAIRS:
        pair_key = " + ".join(sorted([drug_a, drug_b]))
        in_lookup = pair_key in lookup
        print(f"  {drug_a} + {drug_b}: {'IN exact-match lookup (skip)' if in_lookup else 'NOT in lookup - good fallback test case'}")
        if not in_lookup and fallback_pair is None:
            fallback_pair = (drug_a, drug_b)

    if fallback_pair is None:
        print("\nAll candidate pairs were found in the exact-match lookup - "
              "no genuine fallback test available from this candidate list.")
        return

    drug_a, drug_b = fallback_pair
    print(f"\n{'='*70}")
    print(f"Running full pipeline on: {drug_a} + {drug_b} (forcing vector fallback)")
    print(f"{'='*70}\n")

    evidence, retrieval_method = retrieve_evidence(drug_a, drug_b, lookup, collection)
    print(f"Retrieval method used: {retrieval_method}")

    if evidence is None:
        print("No evidence found even via vector fallback - this pair may be too obscure for our corpus.")
        return

    print(f"\nRetrieved evidence (first 300 chars):\n{evidence[:300]}...\n")

    prompt = EXPLANATION_PROMPT.format(
        age=58, drug_a=drug_a, drug_b=drug_b, severity="Use With Caution",
        concurrent_days=45, prior_tolerated=False, evidence=evidence[:2000],
    )

    with log_run("explanation_generation", "FALLBACK-TEST", f"{drug_a} + {drug_b}",
                  extra={"retrieval_method": retrieval_method, "test_run": True}) as run_log:
        text, in_tok, out_tok, model_used = call_llm(prompt)
        run_log["model"] = model_used
        run_log["input_tokens"] = in_tok
        run_log["output_tokens"] = out_tok

    print(f"Generated explanation ({model_used}):\n\n{text}")


if __name__ == "__main__":
    main()
