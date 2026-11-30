"""
Runs the full scan on one PDF with a real LLM and prints the risk report.

Run from the project root:
    python scripts/try_analysis.py test_contract_contractscan.pdf
    python scripts/try_analysis.py test_contract_contractscan.pdf --party Client
"""

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analyzer import NEUTRAL, analyse, find_parties, preamble_text  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.knowledge_base import load_kb  # noqa: E402
from src.llm import DEFAULT_MODEL, GroqLLM  # noqa: E402
from src.parser import parse_contract  # noqa: E402
from src.retriever import Reranker, Retriever  # noqa: E402
from src.vectordb import VectorDB  # noqa: E402

from scripts.load_kb import index_contract  # noqa: E402


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--party", help="role to judge for, e.g. Client; default: the first party found")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
    logging.getLogger("src.parser").setLevel(logging.ERROR)
    logging.getLogger("src.analyzer").setLevel(logging.INFO)

    embedder = Embedder()
    vectordb = VectorDB()
    llm = GroqLLM(model=args.model)

    collection, doc_id = index_contract(args.pdf, embedder, vectordb)
    categories = load_kb()
    results = Retriever(embedder, vectordb, reranker=Reranker()).scan(categories, collection, doc_id)

    parties = find_parties(llm, preamble_text(parse_contract(Path(args.pdf).read_bytes())))
    print("Parties:", "; ".join(f"{p.name} ({p.role})" for p in parties))

    party = args.party or (parties[0].role if parties else NEUTRAL)
    print(f"Judging for: {party}\n")

    start = time.time()
    findings = analyse(llm, results, categories, party)
    print(f"{len(findings)} assessed in {time.time() - start:.1f}s\n")

    for f in findings:
        print(f"[{f.risk_level.upper()}] {f.name}: clause {f.clause_number} (p. {f.page}), favours {f.favours}")
        print(f"  quote{'' if f.quote_verified else ' (UNVERIFIED)'}: {f.quote}")
        print(f"  why: {f.explanation}")
        if f.suggested_rewrite:
            print(f"  fairer: {f.suggested_rewrite}")
        print()


if __name__ == "__main__":
    main()
