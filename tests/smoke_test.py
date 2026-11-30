"""
Smoke test for the parse -> chunk -> embed -> store -> search pipeline.

Run from the project root:
    python tests/smoke_test.py
"""

import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analyzer import (  # noqa: E402
    Assessment,
    AssessmentList,
    PartyList,
    analyse,
    batches,
    cache_path,
    load_cached,
    quote_in_text,
    save_cached,
)
from src.chunker import create_chunks, infer_clause_type, split_sentences  # noqa: E402
from src.llm import strict_schema  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.parser import (  # noqa: E402
    heading_number,
    is_toc_entry,
    join_lines,
    looks_like_title,
    parse_contract,
    parse_text,
)
from src.vectordb import VectorDB  # noqa: E402
from src.knowledge_base import load_kb  # noqa: E402
from src.retriever import Reranker, Retriever  # noqa: E402

PDF_PATH = ROOT / "test_contract_contractscan.pdf"
LABELS_PATH = ROOT / "data" / "eval" / "labels.json"

failures = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f"  ({detail})" if detail and not condition else ""))
    if not condition:
        failures.append(name)


# ---------------------------------------
# Unit checks that need no PDF or model
# ---------------------------------------

check("lines joined with a space", join_lines(["The Supplier", "shall pay"]) == "The Supplier shall pay")
check("hyphenated line break rejoined", join_lines(["this Agree-", "ment"]) == "this Agreement")
check("'Relationship' is not IP", infer_clause_type("Relationship of the Parties") != "Intellectual Property")
check("'IP' still detected", infer_clause_type("Background IP") == "Intellectual Property")
check("'Ltd.' does not split a sentence", len(split_sentences("NovaTech Ltd. is the Supplier. It agrees.")) == 2)

# ---------------------------------------
# Plain-text parser (CUAD style)
# ---------------------------------------

SAMPLE_TEXT = """TABLE OF CONTENTS
ARTICLE I DEFINITIONS 1
ARTICLE II PAYMENT 3
ARTICLE III TERM 5
- ii -
Source: EXAMPLE CO, 10-K, 1/1/2020
The parties agree as follows: ARTICLE I
DEFINITIONS Section 1.01 Terms. "Services" means the services.
Section 1.02 Interpretation. Headings are for convenience only.
ARTICLE II
PAYMENT Section 2.01 Fees. The Client shall pay within 30 days. 1. The first list item. 2. The second item.
ARTICLE III
TERM Section 3.01 Term. This Agreement lasts two years.
"""

text_clauses = parse_text(SAMPLE_TEXT)
text_numbers = [c["clause_number"] for c in text_clauses if c["heading"] != "PREAMBLE"]

check("TOC skipped and ARTICLE I-III found", text_numbers == ["1", "2", "3"], text_numbers)
# The caps title line ("DEFINITIONS") stays as a short unnumbered intro piece
article_one_subs = [s["number"] for s in text_clauses[-3]["sub_clauses"] if s["number"]]
check("Section N.NN sub-clauses under ARTICLE", article_one_subs == ["1.01", "1.02"], article_one_subs)
check("numbered list items are not headings", "2.01" in [s["number"] for s in text_clauses[-2]["sub_clauses"]])
check("page markers and Source lines removed", "Source:" not in " ".join(c["content"] for c in text_clauses))
check(
    "sub-clause offsets point at the source text",
    all(
        SAMPLE_TEXT[s["start"] : s["end"]].split()[:3] == s["text"].split()[:3]
        for c in text_clauses
        for s in c["sub_clauses"]
        if s["start"] is not None
    ),
)
check("'ARTICLE ONE' is a heading", heading_number("ARTICLE ONE DEFINITIONS") == "1")
check("bare 'ARTICLE 2' is not a TOC entry", not is_toc_entry("ARTICLE 2"))
check("'Schedule shall ...' is not a heading", heading_number("Schedule shall constitute a firm order") is None)
check("'Schedule A' is a heading", heading_number("Schedule A Fees") == "Schedule A")
check("title line recognised", looks_like_title("Parties to this Joint Venture Contract"))
check("definition line is not a title", not looks_like_title('"Affiliate" Means, In Relation To Party A'))

# ---------------------------------------
# Quote check and LLM schema (no network)
# ---------------------------------------

CLAUSE = "6.2 The Supplier's total liability shall not exceed the greater of (a) the fees paid in one month, or (b) GBP 500."

check("exact quote accepted", quote_in_text("total liability shall not exceed", CLAUSE))
check(
    "curly quotes, odd spaces and hyphens accepted",
    quote_in_text("Supplier’s total liability", CLAUSE) and quote_in_text("one‑month", "one-month"),
)
check("quote shortened with ... accepted", quote_in_text("total liability shall not exceed ... or (b) GBP 500", CLAUSE))
check("pieces out of order rejected", not quote_in_text("or (b) GBP 500 ... total liability shall not exceed", CLAUSE))
check("invented quote rejected", not quote_in_text("liability is unlimited", CLAUSE))
check("empty quote rejected", not quote_in_text("  ", CLAUSE))

schema = json.dumps(strict_schema(AssessmentList))
check("strict schema has no $ref", "$ref" not in schema and "$defs" not in schema)
check(
    "strict schema: nested objects closed and fully required",
    strict_schema(AssessmentList)["properties"]["assessments"]["items"]["additionalProperties"] is False
    and set(strict_schema(AssessmentList)["properties"]["assessments"]["items"]["required"]) == set(Assessment.model_fields),
)

# ---------------------------------------
# Parser on the test contract
# ---------------------------------------

pdf_bytes = PDF_PATH.read_bytes()
doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]

clauses = parse_contract(pdf_bytes)
headings = [c["heading"] for c in clauses]
full_text = " ".join(c["content"] for c in clauses)

check("11 numbered clauses found", sum(1 for c in clauses if (c["clause_number"] or "").isdigit()) == 11, headings)
check("schedules found", sum(h.upper().startswith("SCHEDULE") for h in headings) == 2, headings)
check("preamble captured", headings[0] == "PREAMBLE")

fused = re.findall(r"\b(?:Supplier|Client|Party|Agreement)(?:shall|may|will|and|the)\b", full_text)
check("no fused words", not fused, fused[:5])

liability = next(c for c in clauses if c["clause_number"] == "6")
check("clause 6 split into sub-clauses", [s["number"] for s in liability["sub_clauses"]] == ["6.1", "6.2", "6.3", "6.4"])

# ---------------------------------------
# Chunker + embedder
# ---------------------------------------

embedder = Embedder()
chunks = create_chunks(clauses, doc_id, embedder)
ids = [c["chunk_id"] for c in chunks]

check("chunk IDs unique", len(ids) == len(set(ids)))
check("chunk IDs prefixed with doc_id", all(i.startswith(doc_id + "_") for i in ids))
check(
    "no chunk exceeds the model limit",
    all(c["tokens"] + 2 <= embedder.max_tokens for c in chunks),
    max(c["tokens"] for c in chunks),
)
check("no empty chunks", all(c["text"].strip() for c in chunks))

# ---------------------------------------
# Vector DB (temporary folder so the real DB is untouched)
# ---------------------------------------

# Chroma keeps files open on Windows, so cleanup errors are ignored
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    vectordb = VectorDB(path=tmp)
    collection = vectordb.get_collection("contracts")

    vectordb.add_chunks(collection, chunks, embedder.embed_texts([c["embed_text"] for c in chunks]))
    check("document is indexed", vectordb.has_document(collection, doc_id))

    # A second contract with the same structure must not overwrite the first
    other_chunks = create_chunks(clauses[:2], "otherdoc", embedder)
    vectordb.add_chunks(collection, other_chunks, embedder.embed_texts([c["embed_text"] for c in other_chunks]))
    check("second document does not overwrite first", collection.count() == len(chunks) + len(other_chunks))

    query = embedder.embed_query("supplier liability for indirect damages")
    results = vectordb.search(collection, query, top_k=3, doc_id=doc_id)

    check("search filtered by doc_id", all(r["metadata"]["doc_id"] == doc_id for r in results))
    check(
        "liability clause is the top hit",
        results[0]["metadata"]["clause_number"] == "6",
        [(r["metadata"]["sub_clause_number"], round(r["score"], 2)) for r in results],
    )

    vectordb.delete_document(collection, "otherdoc")
    check("delete_document removes only that doc", collection.count() == len(chunks))

    # ---------------------------------------
    # Risk knowledge base
    # ---------------------------------------

    categories = load_kb()
    labelled = {label["category"] for label in json.loads(LABELS_PATH.read_text(encoding="utf-8"))}
    by_id = {c.id: c for c in categories}

    check("risk KB loads and validates", len(categories) == 15)
    check("risk KB covers exactly the labelled CUAD categories", {c.cuad_category for c in categories} == labelled)
    check("every category has 2+ search queries", all(len(c.search_queries) >= 2 for c in categories))

    # ---------------------------------------
    # Retrieval with reranking
    # ---------------------------------------

    retriever = Retriever(embedder, vectordb, reranker=Reranker())

    expected_clauses = [
        ("cap_on_liability", "6"),
        ("ip_ownership_assignment", "4"),
        ("governing_law", "10"),
        ("irrevocable_perpetual_license", "4"),
    ]

    for category_id, clause in expected_clauses:
        result = retriever.retrieve(by_id[category_id], collection, doc_id)
        top = result.clauses[0]["metadata"]
        check(
            f"{category_id}: present, top clause {clause}",
            result.present and top["clause_number"] == clause,
            (result.present, top["sub_clause_number"], round(result.top_score, 2)),
        )

    # The test contract has no audit, insurance or non-compete clause
    for category_id in ["audit_rights", "insurance", "non_compete"]:
        result = retriever.retrieve(by_id[category_id], collection, doc_id)
        check(f"{category_id}: not present", not result.present, round(result.top_score, 2))

    scan = retriever.scan(categories, collection, doc_id)
    check("at most `keep` clauses returned", all(len(r.clauses) <= 2 for r in scan))

    # ---------------------------------------
    # LLM analysis with a fake LLM (no network)
    # ---------------------------------------

    class FakeLLM:
        """
        Answers like the real model, with planted mistakes: an invented quote
        for governing law that is fixed when asked again, one for IP that is
        never fixed, and change of control marked not applicable.
        """

        def __init__(self):
            self.calls = 0

        def complete_json(self, messages, model_class, name):

            self.calls += 1
            prompt = messages[-1]["content"]

            if model_class is PartyList:
                return {"parties": [{"name": "NovaTech Solutions Ltd", "role": "Supplier"}]}

            retry = prompt.startswith("Your previous answer had problems")
            assessments = []

            for category_id, chunk_id, text in re.findall(r"## Category (\w+):.*?\n\[(\w+)\] clause [^:]*: ([^\n]+)", prompt, re.S):

                quote = " ".join(text.split()[2:10])

                if category_id == "ip_ownership_assignment" or (category_id == "governing_law" and not retry):
                    quote = "the Client owns everything forever"

                assessments.append(
                    {
                        "category_id": category_id,
                        "chunk_id": chunk_id,
                        "risk_level": "not_applicable" if category_id == "change_of_control" else "high",
                        "favours": "Supplier",
                        "quote": quote,
                        "explanation": "test",
                        "suggested_rewrite": "test",
                    }
                )

            return {"assessments": assessments}

    fake = FakeLLM()
    findings = {f.category_id: f for f in analyse(fake, scan, categories, "Client")}
    found_ids = {r.category_id for r in scan if r.present}

    check("every found category assessed", set(findings) == found_ids, sorted(found_ids - set(findings)))
    check("one request plus one retry", fake.calls == 2, fake.calls)
    check("correct quote verified", findings["cap_on_liability"].quote_verified)
    check("bad quote fixed on retry", findings["governing_law"].quote_verified)
    check(
        "quote still invented after retry is dropped",
        not findings["ip_ownership_assignment"].quote_verified and findings["ip_ownership_assignment"].quote == "",
    )
    check("not_applicable kept for the app to filter", findings["change_of_control"].risk_level == "not_applicable")
    check(
        "findings sorted by risk",
        [f.risk_level for f in findings.values()] == sorted((f.risk_level for f in findings.values()), key=["high", "medium", "low", "not_applicable"].index),
    )

    items = [(by_id[r.category_id], r.clauses) for r in scan if r.present]
    check("small token budget splits the request", len(list(batches(items, max_tokens=300))) > 1)

    path = cache_path(doc_id, "Client", "fake-model", cache_dir=tmp)
    save_cached(path, list(findings.values()))
    check("analysis cache round trip", load_cached(path) == list(findings.values()))
    check("cache key depends on party", path != cache_path(doc_id, "Supplier", "fake-model", cache_dir=tmp))

    # Release Chroma's file handles before the temp folder is removed (Windows)
    del collection, vectordb

print()
print(f"{len(clauses)} clauses, {len(chunks)} chunks, max {max(c['tokens'] for c in chunks)} tokens")

if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)

print("All checks passed")
