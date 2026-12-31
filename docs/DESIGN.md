# RxRelevance: Design Document

RxRelevance triages drug-drug interaction (DDI) alerts. It decides which alerts deserve a pharmacist's attention, explains those alerts using retrieved FDA label text, and logs the alerts it suppresses.

It is a demonstration project built on public and synthetic data. It is not clinically validated and must not be used for patient care.

**Key decisions**

| Decision | Choice |
|---|---|
| Alert type | Drug-drug interactions only |
| Relevance model | Logistic regression, trained on synthetic labels |
| Retrieval | Exact lookup first, vector search as a fallback |
| Use of the LLM | Explanations only, and only for surfaced alerts |
| Suppressed alerts | Logged with their relevance score, never silently dropped |

---

## 1. Problem selection

### 1.1 Why alert relevance

- **Alert fatigue is well documented.** A 2006 review of 17 papers found that clinicians overrode 49-96% of drug safety alerts in computerized order entry systems (van der Sijs et al., JAMIA 2006;13(2):138-47). That research covers order entry, not pharmacy claims adjudication, so it is evidence of the wider problem and not a measurement of this setting.
- **Reducing alert volume is achievable.** In May 2026, First Databank (FDB) reported a 70% reduction in pharmacy alert volume in a community pharmacy setting, using patient-specific consolidation.
- **It sits in a workflow I know.** Drug utilization review at claims adjudication is part of my professional background.

This project does not try to compete with commercial products. It explores a different technical approach, retrieval plus LLM explanation, with an emphasis on making suppression decisions reviewable.

### 1.2 Alternatives considered

| Candidate | Why it was not chosen |
|---|---|
| Inpatient deterioration prediction | A mature space with established products, real-time latency needs, and a likely higher regulatory bar |
| Drug utilization review as a whole | Duplication, dosage, interactions and misuse are different problems; one build would cover none of them well |
| Claims auto-adjudication | A larger business and integration problem that cannot be shown meaningfully with public data |

### 1.3 Why drug-drug interactions only

Explaining an interaction well requires clinical evidence: the mechanism, the severity and how to manage it. That makes retrieval useful. Therapeutic duplication, by contrast, is closer to a simple "same drug class" lookup, where retrieval would add complexity without much benefit.

---

## 2. Which tool does which job

| Job | Tool | Reason |
|---|---|---|
| Score relevance | Logistic regression | Four features and 400 records do not justify a complex model, and the coefficients can be inspected |
| Find evidence for known pairs | Exact lookup | Fast, free and predictable |
| Find evidence for other pairs | Vector search (Chroma, all-MiniLM-L6-v2) | Can surface related text when no direct match exists |
| Write the explanation | Claude | Turning evidence and patient context into readable prose is a language task |
| Record decisions | Structured JSON log | Makes cost, latency and suppression reviewable |

---

## 3. Data and retrieval

### 3.1 Data sources

| Data | Source |
|---|---|
| Interaction text | openFDA drug label API: 8 of the 12 drugs queried are in the saved corpus |
| Training records | 400 synthetic records, labeled by a rule defined in this project |
| Incoming alerts | 8 synthetic alerts, generated separately from the training data |

No real patient data is used. No commercially licensed drug database, such as DrugBank, Lexicomp, Micromedex or FDB, is used.

### 3.2 Why synthetic labels

I did not have access to real pharmacist override data. The labels follow a disclosed rule based on severity, prior tolerance and days of concurrent use, with random noise added. The model therefore shows the technical approach. It says nothing about clinical accuracy.

### 3.3 Chunking

Label text is split at paragraph and sentence boundaries where possible, into chunks of up to 700 characters with a 100-character overlap. This produced 92 chunks.

### 3.4 Evidence limits

The exact lookup finds label passages where both drug names appear together. This confirms that both are mentioned, not that the passage describes an interaction between them. The current lookup covers 10 drug pairs.

### 3.5 Retrieval architecture: hybrid, not vector-only

Known drug pairs are a lookup problem, not a similarity-search problem. Using a vector database for everything would add cost and uncertainty where a direct match already works.

1. **Primary path:** exact lookup of the drug pair.
2. **Fallback path:** vector search, used only when the pair is not in the lookup.

The fallback matters because labels often describe an interaction with a whole drug class instead of naming each drug.

---

## 4. Architecture

```
Incoming DDI alert (already flagged)
        |
        v
Relevance classifier
        |
        +--> Not relevant --> Suppress and log the relevance score
        |
        v
Retrieve evidence
   1. exact lookup
   2. vector search if there is no exact match
        |
        +--> No evidence --> Surface for manual review
        |
        v
Generate explanation from the retrieved evidence
        |
        v
Pharmacist worklist + log (cost, latency, score, retrieval method)
```

---

## 5. Out of scope for v1

- Real-time performance for live claims adjudication
- Alert types other than DDI
- Clinical validation or regulatory review
- Automatic action: a pharmacist always makes the decision

---

## 6. Evaluation and the suppression trade-off

On 100 held-out synthetic records, the classifier reached 68% accuracy. At the default 0.5 cutoff it missed 17 of the 40 relevant alerts. For a safety workflow, that is too many.

Lowering the cutoff changes the trade-off:

| Cutoff | Alerts suppressed (of 100) | Relevant alerts missed (of 40) |
|---|---|---|
| 0.5 (current) | 62 | 17 |
| 0.4 | 55 | 14 |
| 0.3 | 45 | 8 |
| 0.2 | 32 | 1 |

None of the 15 contraindicated pairs in the test set were suppressed at the 0.5 cutoff.

Missing a relevant alert costs more than showing an extra one, so I would favor a low cutoff and accept a smaller reduction in volume. A real deployment would set the cutoff with clinical leaders, on real override and outcome data, using a separate validation set.

There is not yet a formal test set for retrieval accuracy or explanation quality. That is the most important next step.

---

## 7. Findings and known limitations

### 7.1 Tables in label text split poorly

Some FDA labels present interactions as tables. Once flattened to plain text, these become long lists of drug names that lose their row and column meaning. A possible fix is to detect tables and parse them row by row. It has not been built.

### 7.2 Query wording affects retrieval

In testing, a lay-language query ("muscle damage") did not retrieve the relevant passage, while clinical terms ("myopathy rhabdomyolysis") did. For this reason, the pipeline builds fallback queries from structured data, never free text.

The current pipeline uses the two drug names. A separate module, `build_structured_query.py`, adds the FDA pharmacologic class, but it is not yet connected to the main pipeline.

### 7.3 openFDA classification data is incomplete

Not every drug has pharmacologic class data in openFDA. No classification was found for warfarin in the label records checked, although it is a very well-documented drug. Any feature that relies on this field needs a fallback.

### 7.4 One logging gap

Alerts that are surfaced without any evidence appear on the worklist but are not yet written to the log. Every other decision is logged.

---

## 8. Next steps

1. Build a test set of 20-30 interaction pairs to measure retrieval and explanation quality.
2. Lower the suppression cutoff and record the reasoning.
3. Log alerts that have no evidence.
4. Connect pharmacologic class to the fallback query.
