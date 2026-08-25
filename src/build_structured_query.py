"""
build_structured_query.py

Constructs retrieval queries from STRUCTURED DATA ONLY (drug name +
pharmacologic class, both pulled from openFDA) - never from free-typed
language. This directly implements the Section 7.2 design decision:
lay-language query problems don't exist in this pipeline because nothing
in it ever generates a query from casual phrasing.

Pharmacologic class comes from openFDA's own openfda.pharm_class_epc field
(Established Pharmacologic Class) - a real, structured, publicly documented
FDA classification, not something we're inferring or guessing.

WHY THIS RUNS ON YOUR MACHINE: same reason as fetch_ddi_reference.py - this
needs a live openFDA API call, and my sandboxed environment's fetch tool has
shown unreliable query-parameter handling against that specific API. Real
requests-library calls, run with your normal internet access, work correctly.
"""
import requests
import os

BASE_URL = "https://api.fda.gov/drug/label.json"


def get_pharm_class(generic_name: str) -> list:
    """Fetch a drug's pharmacologic classification from openFDA - structured,
    factual data, not free text we're writing ourselves.

    FIX #3 (your suggestion): checking only 5 records was still an
    arbitrary cutoff - if none of those 5 happen to carry classification
    data, we'd give up even if a 6th or 20th record does have it. Fixed by
    requesting up to 100 records (openFDA's practical per-query max) for a
    given generic name - effectively "read through all available label
    filings for this drug" rather than gambling on a small sample."""
    params = {
        "search": f'openfda.generic_name.exact:"{generic_name.upper()}"',
        "limit": 100,
    }
    resp = requests.get(BASE_URL, params=params, timeout=15)
    if resp.status_code != 200:
        return []
    data = resp.json()
    total_available = data.get("meta", {}).get("results", {}).get("total", 0)
    records_checked = len(data.get("results", []))
    if records_checked < total_available:
        print(f"    [note: {generic_name} has {total_available} total label records; checked {records_checked}]")
    if not data.get("results"):
        return []

    field_priority = ["pharm_class_epc", "pharm_class_moa", "pharm_class_pe", "pharm_class_cs"]

    for field in field_priority:
        for result in data["results"]:
            openfda = result.get("openfda", {})
            raw_classes = openfda.get(field, [])
            if raw_classes:
                cleaned = [c.split(" [")[0].strip() for c in raw_classes]
                return cleaned

    return []  # genuinely no classification data of any kind found


def build_structured_query(drug_a: str, drug_b: str) -> str:
    """Build a retrieval query from structured facts only: both drug names,
    plus drug_a's pharmacologic class if available. No free-text description
    of symptoms or effects is ever included - this is the concrete fix for
    the lay-language gap found in Section 7.2 testing."""
    classes_a = get_pharm_class(drug_a)
    classes_b = get_pharm_class(drug_b)

    parts = [drug_a, drug_b]
    if classes_a:
        parts.append(classes_a[0])  # e.g. "CYP3A4 Inhibitor"
    if classes_b:
        parts.append(classes_b[0])

    query = " ".join(parts)
    return query, classes_a, classes_b


if __name__ == "__main__":
    test_pairs = [
        ("clarithromycin", "simvastatin"),
        ("clarithromycin", "digoxin"),
        ("warfarin", "aspirin"),
    ]

    print("Building structured, fact-based queries (no free text, no guessing):\n")
    for drug_a, drug_b in test_pairs:
        query, classes_a, classes_b = build_structured_query(drug_a, drug_b)
        print(f"  {drug_a} + {drug_b}")
        print(f"    {drug_a} pharm class (from openFDA): {classes_a}")
        print(f"    {drug_b} pharm class (from openFDA): {classes_b}")
        print(f"    Constructed query: \"{query}\"\n")
