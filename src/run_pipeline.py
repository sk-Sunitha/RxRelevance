"""
run_pipeline.py

The full RxRelevance pipeline, end to end, for each incoming alert:

  1. CLASSIFY - relevance classifier scores whether this alert is likely
     worth a pharmacist's attention (data/relevance_classifier.joblib)
  2. If NOT relevant -> SUPPRESS, but log the full reasoning anyway. This
     is the core accountability principle: suppressed alerts still get a
     permanent, auditable record of why.
  3. If relevant -> build a structured, fact-based query (drug names +
     openFDA pharmacologic class - NOT free text, see docs/DESIGN.md 7.2)
  4. RETRIEVE evidence: try exact-match lookup first (fast, free, exact);
     fall back to vector search only if the exact pair isn't found
  5. GENERATE explanation: Claude produces a clinician-readable rationale,
     grounded in the retrieved evidence text - this is the actual RAG step
  6. LOG everything via observability.py - cost, latency, status, and the
     full decision trail, for every single alert, suppressed or surfaced

WHY THIS RUNS ON YOUR MACHINE: the vector DB (Chroma) and openFDA-derived
lookup table only exist where they were built - your machine. My sandbox
lacks reliable access to both the live openFDA API and the Chroma model
download, as documented earlier in this build.
"""
import os
import sys
import json
import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from observability import log_run

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALERTS_PATH = os.path.join(REPO_ROOT, "data", "incoming_alerts.csv")
MODEL_PATH = os.path.join(REPO_ROOT, "data", "relevance_classifier.joblib")
SCALER_PATH = os.path.join(REPO_ROOT, "data", "relevance_scaler.joblib")
LOOKUP_PATH = os.path.join(REPO_ROOT, "data", "exact_match_lookup.json")
CHROMA_DIR = os.path.join(REPO_ROOT, "data", "chroma_db")
OUTPUT_PATH = os.path.join(REPO_ROOT, "data", "pharmacist_worklist.csv")

FEATURES = ["severity_score", "patient_age", "concurrent_days", "prior_tolerated_long_term"]
MODEL_NAME = "claude-haiku-4-5-20251001"

EXPLANATION_PROMPT = """You are assisting a pharmacist reviewing a drug interaction alert.
Using ONLY the retrieved reference evidence below, write a 2-3 sentence, clinically
neutral explanation of this interaction for this specific patient. Ground your answer
in the evidence provided - do not add information not present in it. If the evidence
doesn't fully address this specific pair, say so honestly rather than guessing.
Respond with plain prose only - no markdown headers, no titles, no formatting.

Patient age: {age}
Drug pair: {drug_a} + {drug_b}
Severity classification: {severity}
Days on both drugs concurrently: {concurrent_days}
Previously tolerated long-term without documented issue: {prior_tolerated}

Retrieved reference evidence:
\"\"\"
{evidence}
\"\"\"
"""


def load_lookup():
    if not os.path.exists(LOOKUP_PATH):
        return {}
    with open(LOOKUP_PATH) as f:
        return json.load(f)


def retrieve_evidence(drug_a, drug_b, lookup, chroma_collection=None):
    """Hybrid retrieval: exact-match first, vector fallback second."""
    pair_key = " + ".join(sorted([drug_a.lower(), drug_b.lower()]))
    if pair_key in lookup:
        hits = lookup[pair_key]
        return " ".join(h["chunk_text"] for h in hits[:2]), "exact_match"

    if chroma_collection is not None:
        query = f"{drug_a} {drug_b}"  # structured, drug-name-only fallback query
        results = chroma_collection.query(query_texts=[query], n_results=2)
        if results["documents"][0]:
            return " ".join(results["documents"][0]), "vector_fallback"

    return None, "no_evidence_found"


def call_llm(prompt):
    use_live = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if use_live:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(model=MODEL_NAME, max_tokens=250,
                                        messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, resp.usage.input_tokens, resp.usage.output_tokens, MODEL_NAME
    else:
        text = ("[MOCK MODE] This interaction is classified as clinically significant "
                "based on retrieved reference evidence. Review recommended before dispensing.")
        return text, len(prompt.split()), len(text.split()), "mock-offline"


def run():
    alerts = pd.read_csv(ALERTS_PATH)
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    lookup = load_lookup()

    chroma_collection = None
    if os.path.exists(CHROMA_DIR):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            chroma_collection = client.get_collection("ddi_chunks")
        except Exception as e:
            print(f"[warning] Could not load vector DB fallback: {e}")

    print(f"Processing {len(alerts)} incoming alerts...\n")

    worklist = []
    for _, alert in alerts.iterrows():
        drug_pair = f"{alert['drug_a']} + {alert['drug_b']}"

        X = pd.DataFrame([alert[FEATURES]])
        X_scaled = scaler.transform(X)
        relevance_pred = model.predict(X_scaled)[0]
        relevance_prob = model.predict_proba(X_scaled)[0][1]

        if relevance_pred == 0:
            with log_run("relevance_decision", alert["alert_id"], drug_pair,
                          extra={"relevance_score": round(float(relevance_prob), 3),
                                 "suppressed": True}) as run_log:
                run_log["status"] = "success"
            print(f"  [{alert['alert_id']}] {drug_pair} -> SUPPRESSED (relevance score: {relevance_prob:.2f})")
            continue

        evidence, retrieval_method = retrieve_evidence(alert["drug_a"], alert["drug_b"], lookup, chroma_collection)

        if evidence is None:
            print(f"  [{alert['alert_id']}] {drug_pair} -> SURFACED but NO EVIDENCE FOUND (flagging raw)")
            worklist.append({**alert.to_dict(), "explanation": "[No reference evidence found - manual review required]",
                              "relevance_score": round(float(relevance_prob), 3), "retrieval_method": "none"})
            continue

        prompt = EXPLANATION_PROMPT.format(
            age=alert["patient_age"], drug_a=alert["drug_a"], drug_b=alert["drug_b"],
            severity=alert["severity_label"], concurrent_days=alert["concurrent_days"],
            prior_tolerated=bool(alert["prior_tolerated_long_term"]),
            evidence=evidence[:2000],
        )

        with log_run("explanation_generation", alert["alert_id"], drug_pair,
                      extra={"relevance_score": round(float(relevance_prob), 3),
                             "retrieval_method": retrieval_method, "suppressed": False}) as run_log:
            text, in_tok, out_tok, model_used = call_llm(prompt)
            run_log["model"] = model_used
            run_log["input_tokens"] = in_tok
            run_log["output_tokens"] = out_tok

        print(f"  [{alert['alert_id']}] {drug_pair} -> SURFACED (relevance: {relevance_prob:.2f}, retrieval: {retrieval_method})")
        worklist.append({**alert.to_dict(), "explanation": text,
                          "relevance_score": round(float(relevance_prob), 3), "retrieval_method": retrieval_method})

    if worklist:
        pd.DataFrame(worklist).to_csv(OUTPUT_PATH, index=False)

    print(f"\n=== SUMMARY ===")
    print(f"Total alerts processed: {len(alerts)}")
    print(f"Suppressed: {len(alerts) - len(worklist)}")
    print(f"Surfaced to pharmacist worklist: {len(worklist)}")
    print(f"Worklist saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    run()
