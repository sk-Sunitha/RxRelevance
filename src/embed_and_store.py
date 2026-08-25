"""
embed_and_store.py

Builds BOTH retrieval paths from our hybrid architecture (see docs/DESIGN.md
Section 3.5):

1. PRIMARY PATH - exact-match lookup table (drug pair -> chunks mentioning
   both drugs). Fast, free, perfectly accurate for anything in our curated set.
2. FALLBACK PATH - vector embeddings stored in a local Chroma DB, for
   semantic retrieval when the exact pair isn't found (class-level
   interactions, naming variants, novel combinations).

We use Chroma's DEFAULT embedding function (all-MiniLM-L6-v2 via ONNX
runtime) rather than installing the full sentence-transformers + PyTorch
stack. This is a deliberate choice, not just an environment workaround:
it's a smaller install, faster to load, and sufficient for this project's
scale (~150 chunks, not millions) - using a much heavier stack here would be
the same kind of over-engineering we already decided against for the
vector-DB-vs-lookup question in Section 3.5.
"""
import json
import os
import re
import chromadb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNKS_PATH = os.path.join(REPO_ROOT, "data", "chunked_corpus.json")
LOOKUP_PATH = os.path.join(REPO_ROOT, "data", "exact_match_lookup.json")
CHROMA_DIR = os.path.join(REPO_ROOT, "data", "chroma_db")


def build_exact_match_lookup(chunks: list) -> dict:
    """For every pair of drugs that both appear by name in the same chunk's
    text, record that chunk as a direct hit for that pair. This is the
    PRIMARY retrieval path - cheap, exact, no embedding model involved."""
    all_drug_names = sorted(set(c["drug"].lower() for c in chunks))
    lookup = {}

    for chunk in chunks:
        text_lower = chunk["chunk_text"].lower()
        primary_drug = chunk["drug"].lower()

        # Find any OTHER curated drug names mentioned in this chunk's text -
        # these are the pairs this chunk is direct evidence for.
        mentioned_others = [
            d for d in all_drug_names
            if d != primary_drug and re.search(r"\b" + re.escape(d.split()[0]) + r"\b", text_lower)
        ]

        for other_drug in mentioned_others:
            pair_key = " + ".join(sorted([primary_drug, other_drug]))
            lookup.setdefault(pair_key, []).append({
                "chunk_text": chunk["chunk_text"],
                "source_url": chunk["source_url"],
                "found_in_label_for": primary_drug,
            })

    return lookup


def embed_and_store(chunks: list):
    """FALLBACK PATH - embed every chunk and store in a local, persistent
    Chroma collection for semantic search."""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # Fresh collection each run, so repeated runs don't duplicate entries
    try:
        client.delete_collection("ddi_chunks")
    except Exception:
        pass
    collection = client.create_collection("ddi_chunks")

    ids = [f"{c['drug']}_{c['chunk_index']}".replace(" ", "_") for c in chunks]
    documents = [c["chunk_text"] for c in chunks]
    metadatas = [{"drug": c["drug"], "source_url": c["source_url"]} for c in chunks]

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def main():
    with open(CHUNKS_PATH) as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} chunks.\n")

    print("Building exact-match lookup table (primary retrieval path)...")
    lookup = build_exact_match_lookup(chunks)
    with open(LOOKUP_PATH, "w") as f:
        json.dump(lookup, f, indent=2)
    print(f"  Found {len(lookup)} drug-pair combinations with direct evidence.")
    print(f"  Saved to: {LOOKUP_PATH}\n")

    print("Embedding chunks and storing in Chroma (fallback retrieval path)...")
    collection = embed_and_store(chunks)
    print(f"  Stored {collection.count()} chunks in vector DB at: {CHROMA_DIR}\n")

    # Quick sanity check - run one real semantic query to confirm retrieval works
    print("Sanity check - semantic search for 'clarithromycin statin muscle damage':")
    results = collection.query(query_texts=["clarithromycin statin muscle damage risk"], n_results=2)
    for i, doc in enumerate(results["documents"][0]):
        print(f"\n  Result {i+1} (drug: {results['metadatas'][0][i]['drug']}):")
        print(f"  {doc[:200]}...")


if __name__ == "__main__":
    main()
