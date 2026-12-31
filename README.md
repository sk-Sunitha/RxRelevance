# RxRelevance

**Helping pharmacists focus on the drug interaction alerts that matter, without hiding the ones that were suppressed.**

RxRelevance scores drug-drug interaction (DDI) alerts for relevance, retrieves FDA label evidence for the important ones, and uses an LLM to explain them in plain clinical language. Suppressed alerts are logged with their score so they can be reviewed later.

> This is a portfolio project built on public openFDA data and synthetic records. It uses no real patient data, is not clinically validated, and must not be used for patient care.

## The problem

Too many low-value alerts train people to ignore all of them. A [2006 review of 17 papers](https://pmc.ncbi.nlm.nih.gov/articles/PMC1447540) found that clinicians overrode 49-96% of drug safety alerts in computerized order entry systems. That research covers order entry, not pharmacy claims, but alert fatigue is a concern in both.

The problem can be reduced. In 2026, [First Databank reported](https://www.citybiz.co/article/847152/fdb-study-smarter-medication-alerts-reduce-pharmacy-notification-volume-by-70/) a 70% drop in pharmacy alert volume in a community pharmacy setting, using patient-specific consolidation.

This project explores a different technical approach and focuses on one question: **if a system hides an alert, can someone review that decision later?**

## How it works

1. **Score:** a logistic regression model estimates whether an alert is worth a pharmacist's attention.
2. **Suppress and log:** low-relevance alerts are held back, and the decision and score are logged.
3. **Retrieve:** for relevant alerts, the pipeline looks up the exact drug pair first and uses vector search only if there is no match.
4. **Explain:** Claude writes a short explanation, instructed to use only the retrieved evidence.
5. **Hand over:** the alert goes to a pharmacist worklist. A person always makes the decision.

In the saved sample run, 2 of 8 synthetic alerts were surfaced and 6 were suppressed.

## Key product decisions

| Decision | Why |
|---|---|
| Exact lookup before vector search | Known drug pairs are a lookup problem; vector search is for the cases lookup cannot answer |
| LLM for explanations only | Scoring needs to be inspectable, and calling the LLM only for surfaced alerts controls cost |
| Log suppressed alerts | The main risk in reducing alerts is what gets hidden |
| Queries built from structured data | Lay wording missed relevant evidence in testing; clinical terms found it |
| Drug interactions only | One alert type done properly, instead of several done partly |

The full reasoning is in [docs/DESIGN.md](docs/DESIGN.md).

## Results, and the trade-off that matters

On 100 held-out synthetic records, the model reached 68% accuracy. At the default 0.5 cutoff it suppressed 62 alerts but missed 17 of the 40 relevant ones.

Lowering the cutoff to 0.2 would miss 1 instead of 17, while still suppressing 32 alerts. For a safety workflow, I would favor the lower cutoff and accept a smaller reduction in volume. See [section 6 of the design document](docs/DESIGN.md) for the comparison.

## Known limitations

- **Synthetic labels:** the model learns from a rule defined in this project, not from real pharmacist decisions.
- **No formal evaluation set yet** for retrieval accuracy or explanation quality.
- **Small scope:** label text for 8 drugs, with direct evidence for 10 drug pairs.
- **Tables in FDA labels** lose their structure when split into text.
- **Pharmacologic class** is available in a separate module but is not yet connected to the main pipeline.
- **One logging gap:** alerts surfaced without any evidence reach the worklist but are not yet logged.

## Quickstart

```bash
pip install pandas numpy requests langchain-text-splitters chromadb scikit-learn joblib anthropic

# 1. Build the reference data
python src/fetch_ddi_reference.py
python src/chunk_reference_corpus.py
python src/embed_and_store.py

# 2. Train the relevance model
python src/generate_relevance_training_data.py
python src/train_relevance_classifier.py

# 3. Run the pipeline
python src/generate_incoming_alerts.py
python src/run_pipeline.py
```

Set `ANTHROPIC_API_KEY` to generate explanations with Claude. Without it, the pipeline runs in a free offline mode with placeholder text.

## Project structure

```
src/
  fetch_ddi_reference.py               # gets interaction text from openFDA
  chunk_reference_corpus.py            # splits label text into passages
  embed_and_store.py                   # builds the lookup and the vector store
  generate_relevance_training_data.py  # creates synthetic training records
  train_relevance_classifier.py        # trains and checks the relevance model
  generate_incoming_alerts.py          # creates synthetic incoming alerts
  run_pipeline.py                      # runs the full pipeline
  test_vector_fallback.py              # exercises the vector search path
  build_structured_query.py            # adds drug class to queries (not yet connected)
  observability.py                     # cost, latency and decision logging
docs/
  DESIGN.md                            # decisions, trade-offs and limitations
  MODEL_EVAL.md                        # model evaluation report
  CHUNKING_REVIEW.md                   # passage quality review
data/                                  # sample data and saved outputs
logs/                                  # created when the pipeline runs
```

## About

Built by Sunitha K, a healthcare product professional with 11 years in US healthcare, including 9 in pharmacy benefit management.
