"""
Loads the risk knowledge base into the `risk_kb` Chroma collection, and
optionally previews what each category's queries find in a contract.

Run from the project root:
    python scripts/load_kb.py
    python scripts/load_kb.py --preview test_contract_contractscan.pdf
"""

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import create_chunks  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.knowledge_base import kb_text, load_kb  # noqa: E402
from src.parser import parse_contract  # noqa: E402
from src.vectordb import VectorDB  # noqa: E402

KB_COLLECTION = "risk_kb"
CONTRACT_COLLECTION = "contracts"


def load_into_db(categories, embedder, vectordb):

    collection = vectordb.get_collection(KB_COLLECTION)

    vectordb.add(
        collection,
        ids=[c.id for c in categories],
        texts=[kb_text(c) for c in categories],
        embeddings=embedder.embed_texts([kb_text(c) for c in categories]),
        metadatas=[{"id": c.id, "name": c.name, "cuad_category": c.cuad_category} for c in categories],
    )

    return collection


def index_contract(pdf_path, embedder, vectordb):
    """
    Parses, chunks and stores a contract (skipped if already stored).
    """

    pdf_bytes = Path(pdf_path).read_bytes()
    doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]
    collection = vectordb.get_collection(CONTRACT_COLLECTION)

    if not vectordb.has_document(collection, doc_id):
        chunks = create_chunks(parse_contract(pdf_bytes), doc_id, embedder)
        vectordb.add_chunks(collection, chunks, embedder.embed_texts([c["embed_text"] for c in chunks]))

    return collection, doc_id


def search_category(category, collection, doc_id, embedder, vectordb, top_k=3):
    """
    Runs every search query of a category and keeps each chunk's best score.
    """

    best = {}

    for query in category.search_queries:

        results = vectordb.search(collection, embedder.embed_query(query), top_k=top_k, doc_id=doc_id)

        for result in results:
            if result["id"] not in best or result["score"] > best[result["id"]]["score"]:
                best[result["id"]] = result

    return sorted(best.values(), key=lambda r: r["score"], reverse=True)[:top_k]


def preview(categories, pdf_path, embedder, vectordb):

    collection, doc_id = index_contract(pdf_path, embedder, vectordb)

    print(f"\nTop clause per risk category in {Path(pdf_path).name}:\n")
    print(f"{'category':<34} {'score':>5}  {'clause':<8} heading")

    for category in categories:

        top = search_category(category, collection, doc_id, embedder, vectordb)[0]
        metadata = top["metadata"]
        clause = metadata["sub_clause_number"] or metadata["clause_number"] or "-"

        print(f"{category.name:<34} {top['score']:>5.2f}  {clause:<8} {metadata['heading'][:45]}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", help="PDF to run every category's queries against")
    args = parser.parse_args()

    categories = load_kb()
    embedder = Embedder()
    vectordb = VectorDB()

    collection = load_into_db(categories, embedder, vectordb)
    print(f"Loaded {len(categories)} risk categories into '{KB_COLLECTION}' ({collection.count()} stored)")

    if args.preview:
        preview(categories, args.preview, embedder, vectordb)


if __name__ == "__main__":
    main()
