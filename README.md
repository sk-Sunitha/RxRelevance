# RxRelevance

An AI-augmented Drug-Drug Interaction (DDI) alert relevance and explanation
system — built to demonstrate production AI/ML engineering across the full
stack: ML classification, retrieval-augmented generation (RAG), hybrid
retrieval architecture, and audit-grade observability.

**This is a portfolio project built entirely on public, synthetic, and
openFDA data. No real patient data is used anywhere in this repository.**

## The problem

Published literature shows pharmacists override **49-96%** of drug
interaction alerts fired during claims adjudication — not from carelessness,
but because most alerts are generic, class-level warnings rather than
assessments of whether a specific combination matters for a specific patient
right now. FDB (a major drug-data vendor) validated in May 2026 that
patient-specific alert consolidation can reduce alert volume by 70%. This
project demonstrates the same class of solution using a different technical
approach: LLM reasoning grounded in retrieved evidence, rather than a fixed
rules/taxonomy engine — with a specific focus on **suppression
accountability**, an angle not addressed in FDB's public materials.

## What it does

1. **Classifies** each incoming DDI alert's relevance using a trained ML
   model (logistic regression, synthetic training data, sanity-checked
   coefficients) — deciding whether it's likely worth a pharmacist's
   attention or likely boilerplate.
2. **Suppresses** low-relevance alerts — but logs the full decision and
   reasoning anyway. Nothing disappears silently; every suppression is
   auditable after the fact.
3. For relevant alerts, **retrieves real clinical evidence** using a hybrid
   architecture: exact-match lookup first (fast, free, perfectly accurate
   for known pairs), falling back to semantic vector search only when the
   exact pair isn't found (e.g., interactions described at the drug-class
   level rather than by name).
4. **Generates a grounded, patient-specific explanation** using Claude,
   built from a structured, fact-based query (drug names + real openFDA
   pharmacologic classifications — never free-typed language).
5. **Logs everything** — cost, latency, retrieval method, relevance score,
   suppression status — for every single alert processed.

## Why it's built this way — key design decisions

| Decision | Reasoning |
|---|---|
| Hybrid retrieval (exact-match + vector fallback), not vector-DB-only | DDI pairs are largely a finite, enumerable lookup problem; reaching for semantic search by default would be the wrong tool for most cases. Vector search earns its place only for class-level/novel combinations. See `docs/DESIGN.md` §3.5. |
| Queries built from structured data only, never free text | Testing showed lay-language queries ("muscle damage") failed to retrieve evidence that clinical-language queries ("myopathy rhabdomyolysis") found correctly. Rather than hand-building a lay-to-clinical dictionary (a real, decades-old, ~56,000-concept problem — see NLM's OAC CHV), queries are built entirely from real drug names and openFDA-documented pharmacologic classes. See `docs/DESIGN.md` §7.2. |
| Only relevant alerts get an LLM call | Deliberate cost control — no value spent explaining alerts nobody will act on. |
| Suppressed alerts are logged, not dropped | The real risk in any alert-reduction system is what gets hidden, not what gets shown. Every suppression decision is permanently auditable — the core accountability principle this project is built around. |
| Synthetic training labels, explicitly disclosed | No real pharmacist override data is publicly available. The ML classifier's labels are system-defined for demonstration purposes — this is stated plainly wherever the model is discussed, not hidden. Defense: published override-rate literature and FDB's validated results establish the problem class is real, independent of our synthetic training data. |

## Known limitations (found through real testing, documented honestly)

- **Table-structured source content degrades with sentence-based chunking**
  — FDA labels sometimes present interactions as tables; flattened to plain
  text, these produce less coherent chunks than prose sections. A sketched
  fix (detecting table markers, routing to a row-aware parser) is documented
  but not built — a deliberate scoping decision. See `docs/DESIGN.md` §7.1.
- **Not every drug has full pharmacologic classification data in openFDA**
  — warfarin, despite being extremely well-documented clinically, has zero
  classification data across all its label records (likely because it
  predates FDA's structured tagging initiative by decades). Confirmed via
  exhaustive investigation, not assumed. See `docs/DESIGN.md` §7.3.

## Quickstart

```bash
pip install requests langchain-text-splitters chromadb scikit-learn joblib anthropic

# Build the reference corpus (run in order):
python src/fetch_ddi_reference.py          # pull real DDI text from openFDA
python src/chunk_reference_corpus.py        # split into retrievable chunks
python src/embed_and_store.py               # build hybrid retrieval (lookup + vector DB)

# Train the relevance classifier:
python src/generate_relevance_training_data.py
python src/train_relevance_classifier.py

# Run the full pipeline:
python src/generate_incoming_alerts.py
python src/run_pipeline.py
```

Set `ANTHROPIC_API_KEY` as an environment variable for real Claude-generated
explanations; without it, the pipeline runs in a free offline mock mode.

## Project structure

```
src/
  fetch_ddi_reference.py          # pulls real DDI text from openFDA (public API)
  chunk_reference_corpus.py       # boundary-aware chunking, not arbitrary cuts
  embed_and_store.py              # builds both retrieval paths (lookup + vector DB)
  build_structured_query.py       # fact-based query construction (no free text)
  generate_relevance_training_data.py  # synthetic ML training data
  train_relevance_classifier.py   # trains + sanity-checks the relevance model
  generate_incoming_alerts.py     # synthetic "live" alerts for pipeline testing
  run_pipeline.py                 # the full end-to-end pipeline
  test_vector_fallback.py         # forces and verifies the vector fallback path
  observability.py                # cost/latency/audit logging, reused from prior project
docs/
  DESIGN.md                       # full design rationale, decisions, and findings
  MODEL_EVAL.md                   # classifier evaluation report (auto-generated)
  CHUNKING_REVIEW.md              # human-readable chunk quality review (auto-generated)
data/                             # generated output (not committed)
logs/
  pipeline_runs.jsonl             # permanent audit log of every decision
```

## What this project demonstrates

This was built to close a specific gap: proving hands-on AI/ML engineering
capability (training, RAG, retrieval architecture, evals-oriented thinking)
alongside — not instead of — deep PBM/DUR domain expertise built over 15
years in pharmacy claims adjudication and Medicaid/Medicare programs. Every
design decision in `docs/DESIGN.md` is backed by a real test result, not a
hypothetical — including two genuine bugs found through deliberate testing,
root-caused, and fixed, documented in full.

## Background

Built by Sunitha K, drawing on 15+ years in PBM claims adjudication, Drug
Utilization Review, and Medicaid/Medicare pharmacy programs.
