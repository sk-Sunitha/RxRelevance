"""
quick_query_test.py

Standalone diagnostic - NOT part of the main pipeline. Run this after
embed_and_store.py has already built the Chroma vector DB.

PURPOSE: we found that a lay-language query ("muscle damage") failed to
retrieve the correct chunk (clarithromycin + lovastatin/simvastatin
contraindication), even though that chunk exists in the corpus. This script
tests several phrasings of the same underlying question to isolate whether
this is:
  (a) a query-phrasing gap (lay terms vs. clinical terms) - fixable by
      controlling how we phrase queries in the real pipeline, or
  (b) a deeper embedding-model limitation - would need a bigger decision
      about swapping to a medically-trained embedding model.
"""
import os
import chromadb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(REPO_ROOT, "data", "chroma_db")

TEST_QUERIES = [
    "clarithromycin statin muscle damage",
    "clarithromycin simvastatin myopathy rhabdomyolysis",
    "clarithromycin lovastatin contraindicated",
    "clarithromycin statin toxicity risk increased exposure",
]

EXPECTED_KEYWORDS = ["lovastatin", "simvastatin", "myopathy", "rhabdomyolysis"]


def main():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection("ddi_chunks")

    print(f"Testing {len(TEST_QUERIES)} query phrasings against the same underlying question")
    print(f"(all should ideally surface the clarithromycin + lovastatin/simvastatin chunk)\n")
    print("=" * 80)

    for query in TEST_QUERIES:
        print(f"\nQuery: \"{query}\"")
        results = collection.query(query_texts=[query], n_results=2)

        for i, doc in enumerate(results["documents"][0]):
            drug = results["metadatas"][0][i]["drug"]
            hit = any(kw in doc.lower() for kw in EXPECTED_KEYWORDS)
            marker = "  <-- CONTAINS EXPECTED ANSWER" if hit else ""
            print(f"  Result {i+1} (drug: {drug}){marker}")
            print(f"    {doc[:180]}...")

        print("-" * 80)

    print("\nSUMMARY: look above for '<-- CONTAINS EXPECTED ANSWER' markers.")
    print("If clinical-language queries (2, 3, 4) find it but the lay-language")
    print("query (1) doesn't -> this is a fixable query-phrasing issue.")
    print("If NONE of them find it -> the embedding model itself may need to change.")


if __name__ == "__main__":
    main()
