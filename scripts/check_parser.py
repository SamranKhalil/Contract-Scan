"""
Runs the parser and chunker over many contracts and flags suspect results.

Run from the project root:
    python scripts/check_parser.py --cuad data/CUAD/test.json --labels data/eval/labels.json
    python scripts/check_parser.py --pdfs data/CUAD/pdfs
    python scripts/check_parser.py --cuad data/CUAD/test.json --show "LohaCompany"
"""

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import create_chunks  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.parser import parse_contract, parse_text  # noqa: E402

# Thresholds for flagging a contract as suspect
MIN_HEADINGS = 3
MAX_PREAMBLE_SHARE = 0.40
MAX_CLAUSE_SHARE = 0.50
MIN_LENGTH_FOR_HEADINGS = 5000

# Gold spans longer than this cannot fit in one chunk anyway
MAX_SPAN_TOKENS = 200


class WarningCounter(logging.Handler):
    """
    Counts parser warnings so the report can show when fallbacks fired.
    """

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def load_contracts(args):
    """
    Yields (title, parse function input, kind) for PDFs or CUAD text.
    """

    if args.pdfs:
        for path in sorted(Path(args.pdfs).glob("*.pdf")):
            yield path.stem, path.read_bytes(), "pdf"

    if args.cuad:
        with open(args.cuad, encoding="utf-8") as f:
            documents = json.load(f)["data"]

        for document in documents[: args.limit]:
            yield document["title"], document["paragraphs"][0]["context"], "text"


def check_contract(title, source, kind, embedder, warnings):

    warnings.messages.clear()

    clauses = parse_text(source) if kind == "text" else parse_contract(source)
    chunks = create_chunks(clauses, "doc", embedder) if clauses else []

    lengths = [len(c["content"]) for c in clauses]
    total = sum(lengths) or 1
    preamble = sum(len(c["content"]) for c in clauses if c["heading"] == "PREAMBLE")
    headings = sum(1 for c in clauses if c["heading"] != "PREAMBLE")

    result = {
        "title": title,
        "headings": headings,
        "chunks": len(chunks),
        "max_tokens": max((c["tokens"] for c in chunks), default=0),
        "preamble_share": preamble / total,
        "largest_clause_share": max(lengths, default=0) / total,
        "relaxed": sum("relaxing" in m for m in warnings.messages),
        "clauses": clauses,
        "chunk_list": chunks,
    }

    reasons = []

    # A one-page letter legitimately has no numbered clauses
    if headings < MIN_HEADINGS and total > MIN_LENGTH_FOR_HEADINGS:
        reasons.append("few headings")
    if result["preamble_share"] > MAX_PREAMBLE_SHARE and total > MIN_LENGTH_FOR_HEADINGS:
        reasons.append("big preamble")
    if headings and result["largest_clause_share"] > MAX_CLAUSE_SHARE:
        reasons.append("one huge clause")

    result["reasons"] = reasons

    return result


def span_coverage(results, labels, embedder):
    """
    For every gold span, counts how many chunks it is spread across.
    """

    chunks_by_title = {r["title"]: r["chunk_list"] for r in results}
    buckets = Counter()
    short_buckets = Counter()

    for label in labels:

        chunks = chunks_by_title.get(label["title"])

        if chunks is None:
            continue

        for span in label["spans"]:

            overlapping = sum(
                1
                for c in chunks
                if c["start"] is not None and c["start"] < span["end"] and c["end"] > span["start"]
            )

            bucket = "lost" if overlapping == 0 else "1" if overlapping == 1 else "2" if overlapping == 2 else "3+"
            buckets[bucket] += 1

            if embedder.count_tokens(span["text"]) <= MAX_SPAN_TOKENS:
                short_buckets[bucket] += 1

    return buckets, short_buckets


def print_buckets(name, buckets):

    total = sum(buckets.values()) or 1
    parts = ", ".join(f"{k} chunk(s): {buckets[k]} ({buckets[k] / total:.0%})" for k in ["1", "2", "3+", "lost"])

    print(f"  {name:<22} n={total:<5} {parts}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--pdfs", help="folder of PDF contracts")
    parser.add_argument("--cuad", help="CUAD JSON file (e.g. data/CUAD/test.json)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--labels", help="labels.json for the gold span coverage check")
    parser.add_argument("--show", help="print the headings of contracts whose title contains this")
    args = parser.parse_args()

    if not args.pdfs and not args.cuad:
        parser.error("pass --pdfs and/or --cuad")

    warnings = WarningCounter()
    logging.getLogger("src.parser").addHandler(warnings)
    logging.getLogger("src.parser").propagate = False

    embedder = Embedder()
    results = []

    for title, source, kind in load_contracts(args):

        if args.show and args.show.lower() not in title.lower():
            continue

        result = check_contract(title, source, kind, embedder, warnings)
        results.append(result)

        if args.show:
            print(f"\n## {title}")
            for clause in result["clauses"]:
                numbers = [s["number"] for s in clause["sub_clauses"] if s["number"]]
                print(f"  {clause['heading'][:70]!r:<74} subs={len(numbers)} chars={len(clause['content'])}")

    if not results:
        print("No contracts matched")
        return

    print(f"\n{'title':<50} {'head':>4} {'chunks':>6} {'maxtok':>6} {'pre%':>5} {'big%':>5}  flags")

    for r in results:
        flags = ", ".join(r["reasons"] + (["relaxed"] if r["relaxed"] else []))
        print(
            f"{r['title'][:50]:<50} {r['headings']:>4} {r['chunks']:>6} {r['max_tokens']:>6} "
            f"{r['preamble_share']:>5.0%} {r['largest_clause_share']:>5.0%}  {flags}"
        )

    suspect = [r for r in results if r["reasons"]]
    reasons = Counter(reason for r in suspect for reason in r["reasons"])

    print(f"\n{len(results) - len(suspect)}/{len(results)} contracts OK ({1 - len(suspect) / len(results):.0%})")
    print(f"suspect: {dict(reasons)}")

    if args.labels:
        with open(args.labels, encoding="utf-8") as f:
            labels = json.load(f)

        buckets, short_buckets = span_coverage(results, labels, embedder)

        print("\nGold span coverage (how many chunks each labelled span is spread across):")
        print_buckets("all spans", buckets)
        print_buckets(f"spans <= {MAX_SPAN_TOKENS} tokens", short_buckets)


if __name__ == "__main__":
    main()
