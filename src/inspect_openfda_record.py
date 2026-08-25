"""
inspect_openfda_record.py

Diagnostic tool - prints the COMPLETE raw openfda metadata block for a given
drug, so you can investigate directly why a field (like pharm_class_epc) is
empty, rather than just being told the answer.

Things worth checking when a field comes back empty:
  1. Does the "openfda" section exist at all for this record?
  2. Are there OTHER pharm_class fields with different names
     (pharm_class_moa, pharm_class_pe, pharm_class_cs)? openFDA has several
     classification schemes - EPC (Established Pharmacologic Class) is only
     one of them.
  3. Does the record itself look like the right drug, or did we accidentally
     match an unrelated product (e.g. a combination product, a different
     formulation, an older label version)?
"""
import requests
import json
import sys

BASE_URL = "https://api.fda.gov/drug/label.json"


def inspect(generic_name: str):
    params = {
        "search": f'openfda.generic_name.exact:"{generic_name.upper()}"',
        "limit": 1,
    }
    resp = requests.get(BASE_URL, params=params, timeout=15)
    print(f"HTTP status: {resp.status_code}")

    if resp.status_code != 200:
        print("Request failed - no data to inspect.")
        return

    data = resp.json()
    if not data.get("results"):
        print("No results found for this drug name at all.")
        return

    result = data["results"][0]
    openfda = result.get("openfda", {})

    print(f"\nFull 'openfda' block for the matched record:\n")
    print(json.dumps(openfda, indent=2))

    print(f"\n--- Quick check of all pharm_class variants ---")
    for field in ["pharm_class_epc", "pharm_class_moa", "pharm_class_pe", "pharm_class_cs"]:
        value = openfda.get(field, "NOT PRESENT")
        print(f"  {field}: {value}")

    print(f"\n--- What product did we actually match? ---")
    print(f"  brand_name: {openfda.get('brand_name')}")
    print(f"  generic_name: {openfda.get('generic_name')}")
    print(f"  manufacturer_name: {openfda.get('manufacturer_name')}")
    print(f"  product_type: {openfda.get('product_type')}")
    print(f"  route: {openfda.get('route')}")


if __name__ == "__main__":
    drug = sys.argv[1] if len(sys.argv) > 1 else "warfarin"
    print(f"Inspecting openFDA record for: {drug}\n")
    inspect(drug)
