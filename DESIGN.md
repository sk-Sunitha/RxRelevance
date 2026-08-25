# Design Document: RxRelevance (finalized name)

**Status:** APPROVED — decisions below are finalized. Ready to build.

**Finalized decisions:**
1. **Name:** RxRelevance
2. **Scope:** DDI (Drug-Drug Interaction) only for v1 — confirmed
3. **ML classifier:** Synthetic-label relevance classifier, explicitly labeled as a demonstration model. Defense for using synthetic data: published literature shows 49-96% DUR alert override rates, and FDB's May 2026 research validated a 70% alert-volume reduction using patient-specific consolidation — this justifies the *value of the solution class* independent of the fact that training labels here are synthetic and system-decided, not clinically sourced.
4. **Eval set:** ~20-30 hand-curated DDI pairs — confirmed

---

## 1. Problem Selection — why this problem, justified

### 1.1 The candidate problems we considered, and why they were rejected

| Candidate | Why rejected as the primary build |
|---|---|
| Ward Flow Sentinel (NEWS2/ICU deterioration) | Space is mature and dominated by an entrenched incumbent (Epic Deterioration Index, embedded in the dominant US EHR) plus a published superior competitor (eCART). Real-time latency and regulatory bar (likely FDA SaMD) are also a much higher build cost than is reasonable for a portfolio project. Parked, not abandoned — good future work once you have an offer in hand. |
| Retrospective DUR generally (broad) | Too broad to build well in one pass — "therapeutic duplication, interactions, dosage, abuse/misuse, off-label use" as one system is unfocused. Needs narrowing (see 1.3). |
| India PM-JAY auto-adjudication | Real, current, government-invited (the 2026 hackathon), but this is a *business* opportunity, not a portfolio-credibility build — different goal, different timeline, shouldn't be conflated with "get hired at Director level this year." Parked for separate evaluation later. |

### 1.2 Why DUR alert consolidation, specifically, is the right problem

- **It's real, current, and unsolved at the point you have direct SME credibility in** — concurrent/prospective DUR, at claims adjudication, is where you've actually worked, not an adjacent domain you're guessing about.
- **Override rates of 49–96%** in published literature confirm this is a genuine, unresolved patient-safety problem, not a hypothetical.
- **FDB (a market leader) validated the approach** (70% alert-volume reduction via patient-specific consolidation) in May 2026 — recent enough that this is not a solved, saturated space, but proven enough that the underlying thesis isn't speculative.
- **Honest positioning, agreed earlier in this conversation:** this is *not* a claim to out-build FDB. It's a demonstration of the same class of problem, solved with a different technical approach (LLM reasoning + RAG vs. their proprietary rules/taxonomy engine), with suppression-accountability as the specific angle FDB's public materials don't address.

### 1.3 Narrowing the scope — the specific decision this design makes

RetroDUR/DUR broadly covers: therapeutic duplication, drug-drug interaction (DDI), excessive duration, drug-disease contraindication, dosage errors, abuse/misuse. Building all of these in one pass would be unfocused and none would be done well.

**Decision: this build focuses on Drug-Drug Interaction (DDI) alerts only, in v1.**

**Justification:**
- DDI is the pattern type that most genuinely *needs* retrieved clinical knowledge (interaction mechanism, severity, management guidance) to explain well — this makes it the right problem for demonstrating RAG meaningfully. Therapeutic duplication, by contrast, is closer to a simple lookup ("same drug class") and wouldn't showcase retrieval-augmented reasoning honestly — it would be RAG for RAG's sake, not because the problem needs it.
- DDI severity classification is well-documented in public sources (see Section 3), so we can build this without inventing clinical logic or needing proprietary data.

**Open question for you:** do you agree DDI is the right narrow starting scope, or would you rather start with a different alert type? This is the single most consequential scoping decision in this document — worth deciding deliberately before anything else.

---

## 2. How This Build Maps to Each Concept You Named

| Concept | Where it lives in this design | Why it's genuinely needed here, not bolted on |
|---|---|---|
| **ML training** | A small classifier predicting *alert relevance* (likely-to-be-clinically-actionable vs. likely-boilerplate) from synthetic patient/drug features | This is new vs. your first two projects — those used deterministic rules + LLM only, no trained model |
| **Transformers / Embeddings** | A pretrained sentence-transformer embedding model converts drug-interaction reference text into vectors | Standard, honest use of transformer architecture — not training one from scratch, which would be disproportionate for this project |
| **Vector DB** | Embedded reference passages stored in a free, self-hostable vector DB (Qdrant or Chroma) | Enables retrieval in step below |
| **RAG** | Before the LLM explains a DDI alert, it retrieves the relevant interaction reference passage(s) from the vector DB, and grounds its explanation in that retrieved text | This is the actual definition of RAG — retrieval feeding generation — not just prompting with static instructions, which is what your first two projects did |
| **LLM** | Claude generates the final, patient-specific, clinician-readable rationale, now grounded in retrieved evidence + patient context | Same pattern as before, upgraded by retrieval |
| **Evals** | A held-out test set of known drug-pair interactions with expected severity/management guidance; measure retrieval accuracy (did it pull the right passage) and generation quality (does the explanation match expected clinical guidance) | New discipline vs. your first two projects, which measured cost/latency/failure, not output *correctness* |
| **Observability (carried over, not new)** | Same cost/latency/failure logging pattern from Adherence Sentinel/DUR work | Proven pattern, reused deliberately, not rebuilt from scratch |

---

## 3. Data Sources — all public, justified individually

| Data need | Proposed source | Why this is safe/appropriate |
|---|---|---|
| Synthetic patient claims (drug pairs, dosing, timing) | Self-generated (same method as Adherence Sentinel) | Fully synthetic, no real patient data, reproducible |
| DDI reference text for the RAG corpus | **openFDA Structured Product Labeling (SPL) API** — the FDA's public, official drug label database, which includes free-text "Drug Interactions" sections per labeled product | Genuinely public, government-sourced, citable — avoids any proprietary drug-knowledge-base licensing (DrugBank, Lexicomp, First Databank's own data are all commercially licensed and explicitly out of scope) |
| Ground-truth eval set (known interaction pairs + expected severity) | Manually curated small set (~20-30 pairs), sourced from openFDA labels + published, citable clinical literature | Small enough to build and verify by hand; avoids needing a licensed interaction database |

**Explicit exclusion, stated for the record:** no DrugBank, Lexicomp, Micromedex, First Databank, or any other commercially licensed drug-interaction database is used anywhere in this project. This is a deliberate constraint, not an oversight — it keeps the entire project legally clean and fully reproducible by anyone reading the repo.

---

## 3.5 Retrieval Architecture — Hybrid, Not Vector-DB-Only (decision + justification)

**This section documents a deliberate build decision, made after review, and is
kept visible in this design doc on purpose — the reasoning itself is part of
what this project demonstrates, not just the final architecture.**

### The question we asked before defaulting to a vector DB

Drug-drug interaction pairs are a finite, enumerable set (DrugA + DrugB →
interaction text) — structurally a **lookup problem**, not inherently a
similarity-search problem. Reaching for a vector DB by default, without asking
whether the problem actually needs semantic search, would be optimizing for
"using the trendy component" over "choosing the right tool for the job" — and
that distinction is precisely what this project is meant to demonstrate.

### Where a vector DB genuinely earns its place here

- openFDA label text is often free-text prose describing interaction risk with
  an entire **drug class**, not a clean enumerated list of named pairs —
  finding the right passage for a specific second drug requires recognizing
  class membership, which exact-match lookup cannot do but semantic retrieval can.
- Brand vs. generic naming and combination-product variants mean the same
  interaction may be described under different surface text.
- Generalizing to drug pairs outside our hand-curated set — semantic retrieval
  can surface the closest relevant passage where strict lookup returns nothing.

### Final architecture: hybrid retrieval, not vector-DB-only

1. **Primary path — exact structured lookup** (drug pair → known reference
   passage) for anything in the curated set. Fast, free, perfectly accurate.
   No vector search invoked at all for the common case.
2. **Fallback path — vector search** triggers only when the exact-match
   lookup fails: class-level interactions, naming variants, novel combinations
   not in the curated set.

This keeps the system's default behavior deterministic and cheap (same "rules
where rules are correct" principle used throughout every prior project), and
reserves semantic retrieval for the specific cases that actually require it.

---

## 4. Architecture Overview

```
Synthetic claims (patient, drug pair, dose, timing)
        │
        ▼
[Deterministic DDI flag check]  ← same "rules where rules already work" principle
        │ (only flagged pairs proceed)
        ▼
[ML relevance classifier]  ← NEW: predicts is-this-likely-actionable
        │
        ▼
[RAG retrieval: embed query → search vector DB → top-k reference passages]  ← NEW
        │
        ▼
[LLM generation: patient context + retrieved evidence → clinician-readable rationale]
        │
        ▼
[Observability log: cost, latency, retrieval-hit, classifier-score, status]  ← carried over
        │
        ▼
[Suppressed vs. surfaced alert, with full audit trail either way]  ← the accountability principle from our earlier discussion
```

---

## 5. What's Explicitly Out of Scope for v1

- Real-time/production latency constraints (this is a portfolio build, not a claims-adjudication-path system — same honest distinction we made for DUR's real-time vs. async design earlier)
- Any alert type other than DDI (duplication, dosage, contraindication — future work, not v1)
- Regulatory/FDA SaMD-level validation (explicitly a demonstration project, stated as such in the README, same pattern as prior projects)

---

## 6. Open Questions for Your Review

1. **Name:** RxSignal, or one of the alternatives, or something else entirely?
2. **Scope:** Agree with DDI-only for v1, or prefer a different alert type as the starting focus?
3. **ML classifier target:** Comfortable with a synthetic-label relevance classifier (since real override-rate data isn't available to us), clearly labeled as a demonstration model, not clinically validated?
4. **Eval set size:** Is ~20-30 hand-curated interaction pairs sufficient for a credible eval demonstration, or do you want a larger set (more effort, stronger evidence)?

Nothing gets built until you've weighed in on these four.
