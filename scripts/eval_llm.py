"""
Evaluates the LLM step (step 5) on the CUAD test half:

1. Detection: does the LLM's not_applicable filter improve present / absent
   accuracy over retrieval alone, and does it pick the labelled clause?
2. Quotes: how often a quote passes the check first time, after the retry,
   or is dropped.
3. Consistency: the same contracts judged for both parties. A clause both
   runs say favours party A should never be riskier for A than for B.

Results are appended one contract at a time, so a run stopped by the free
tier's limits continues where it left off when started again.

Run from the project root:
    python scripts/eval_llm.py                  # everything (resumes)
    python scripts/eval_llm.py --limit 2        # quick check
    python scripts/eval_llm.py --from-results   # recompute the numbers only
"""

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analyzer import NEUTRAL, RISK_ORDER, analyse, find_parties, preamble_text  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.knowledge_base import load_kb  # noqa: E402
from src.llm import GroqLLM, RateLimited  # noqa: E402
from src.parser import parse_text  # noqa: E402
from src.retriever import Reranker, Retriever  # noqa: E402
from src.vectordb import VectorDB  # noqa: E402

from scripts.eval_retrieval import (  # noqa: E402
    CUAD_PATH,
    EVAL_COLLECTION,
    LABELS_PATH,
    detection_metrics,
    doc_id_for,
    index_contracts,
    overlaps,
    split_for,
)

DETECTION_PATH = ROOT / "data" / "eval" / "llm_results.jsonl"
CONSISTENCY_PATH = ROOT / "data" / "eval" / "llm_consistency.jsonl"


def read_rows(path):

    if not path.exists():
        return []

    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_row(path, row):

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def wait_seconds(error, default=600):
    """
    Groq's 429 message says when to retry ("Please try again in 13m51.168s").
    """

    match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", str(error))

    if not match or not any(match.groups()):
        return default

    hours, minutes, seconds = (float(g or 0) for g in match.groups())

    return hours * 3600 + minutes * 60 + seconds + 5


def candidate(clause):

    metadata = clause["metadata"]

    return {"chunk_id": clause["id"], "start": metadata["start"], "end": metadata["end"]}


# ---------------------------------------
# Runs (each appends one row per contract)
# ---------------------------------------


def run_detection(documents, labels, categories, retriever, llm):

    labels_by_key = {(l["title"], l["category"]): l for l in labels}
    collection = retriever.vectordb.get_collection(EVAL_COLLECTION)
    done = {row["title"] for row in read_rows(DETECTION_PATH)}

    for i, document in enumerate(documents, 1):

        title = document["title"]

        if title in done:
            continue

        start = time.time()
        results = retriever.scan(categories, collection, doc_id_for(title))
        findings = {f.category_id: f for f in analyse(llm, results, categories, NEUTRAL)}

        row = {"title": title, "categories": {}}

        for category, result in zip(categories, results):

            label = labels_by_key[(title, category.cuad_category)]
            finding = findings.get(category.id)

            row["categories"][category.cuad_category] = {
                "gold_present": label["present"],
                "gold_spans": label["spans"],
                "retrieved": result.present,
                "candidates": [candidate(c) for c in result.clauses],
                "llm": None if finding is None else {
                    key: value for key, value in asdict(finding).items() if key != "clause_text"
                },
            }

        append_row(DETECTION_PATH, row)
        print(f"  detection {i}/{len(documents)} ({time.time() - start:.0f}s, {llm.usage}): {title[:50]}", flush=True)


def run_consistency(documents, categories, retriever, llm, n):
    """
    Judges the first n contracts with two named parties once for each party.
    """

    collection = retriever.vectordb.get_collection(EVAL_COLLECTION)
    rows = read_rows(CONSISTENCY_PATH)
    done = {(row["title"], row["party"]) for row in rows if "party" in row}
    known_roles = {row["title"]: [row["party"], row["other"]] for row in rows if "party" in row}
    skipped = {row["title"] for row in rows if row.get("skip")}
    used = 0

    for document in documents:

        if used >= n:
            break

        title = document["title"]

        if title in skipped:
            continue

        # Parties found on an earlier (interrupted) run are reused, not asked again
        roles = known_roles.get(title)

        if roles is None:
            context = document["paragraphs"][0]["context"]
            roles = list(dict.fromkeys(p.role for p in find_parties(llm, preamble_text(parse_text(context)))))

        # Needs two parties with different roles to compare
        if len(roles) < 2:
            append_row(CONSISTENCY_PATH, {"title": title, "skip": True})
            continue

        used += 1
        results = retriever.scan(categories, collection, doc_id_for(title))

        for party, other in ((roles[0], roles[1]), (roles[1], roles[0])):

            if (title, party) in done:
                continue

            findings = analyse(llm, results, categories, party)
            append_row(
                CONSISTENCY_PATH,
                {"title": title, "party": party, "other": other, "findings": [asdict(f) for f in findings]},
            )

        print(f"  consistency {used}/{n} ({llm.usage}): {title[:50]}", flush=True)


# ---------------------------------------
# Metrics
# ---------------------------------------


def detection_report(rows):

    pairs = [cell for row in rows for cell in row["categories"].values()]

    def flagged_by_llm(cell):
        return cell["retrieved"] and (cell["llm"] is None or cell["llm"]["risk_level"] != "not_applicable")

    print(f"\nDetection on {len(rows)} held-out CUAD contracts ({len(pairs)} contract-category pairs):")
    print(f"  {'':<26} {'precision':>10} {'recall':>7} {'f1':>6}")

    for name, flag in (("retrieval only", lambda c: c["retrieved"]), ("retrieval + LLM filter", flagged_by_llm)):

        # detection_metrics expects score rows; 1.0 / 0.0 with threshold 0.5 encodes the flag
        scored = [{"present": c["gold_present"], "x_top_score": float(flag(c)), "category": ""} for c in pairs]
        m = detection_metrics(scored, "x", {"default": 0.5})
        print(f"  {name:<26} {m['precision']:>10.1%} {m['recall']:>7.1%} {m['f1']:>6.1%}")

    rejected = [c for c in pairs if c["retrieved"] and not flagged_by_llm(c)]
    print(
        f"  LLM rejected {len(rejected)} retrieved categories: "
        f"{sum(not c['gold_present'] for c in rejected)} were wrong matches, "
        f"{sum(c['gold_present'] for c in rejected)} were real"
    )

    # Which clause is shown: the retriever's top pick vs the LLM's choice of the candidates
    chosen = [c for c in pairs if c["gold_present"] and flagged_by_llm(c) and c["llm"]]
    retriever_hits = sum(overlaps(c["candidates"][0], c["gold_spans"]) for c in chosen)
    llm_hits = sum(
        overlaps(next(x for x in c["candidates"] if x["chunk_id"] == c["llm"]["chunk_id"]), c["gold_spans"])
        for c in chosen
    )
    any_hits = sum(any(overlaps(x, c["gold_spans"]) for x in c["candidates"]) for c in chosen)

    print(f"\nClause shown, on {len(chosen)} correctly flagged categories (overlaps the lawyer-labelled text):")
    print(f"  retriever's top clause   {retriever_hits / len(chosen):.1%}")
    print(f"  LLM's chosen clause      {llm_hits / len(chosen):.1%}")
    print(f"  best possible (either)   {any_hits / len(chosen):.1%}")


def quote_report(findings, label):

    judged = [f for f in findings if f["risk_level"] != "not_applicable"]
    first = sum(f["quote_verified"] and not f["retried"] for f in judged)
    fixed = sum(f["quote_verified"] and f["retried"] for f in judged)
    dropped = sum(not f["quote_verified"] for f in judged)

    print(f"\nQuotes ({label}, {len(judged)} judged clauses):")
    print(f"  verified first time    {first / len(judged):.1%}")
    print(f"  verified after retry   {fixed / len(judged):.1%}")
    print(f"  dropped (never shown)  {dropped / len(judged):.1%}")


def consistency_report(rows):

    runs = {(row["title"], row["party"]): row for row in rows}
    agree = consistent = compared = 0

    for (title, party), row in runs.items():

        other = runs.get((title, row["other"]))

        # Count each pair of runs once
        if other is None or party > row["other"]:
            continue

        mine = {f["category_id"]: f for f in row["findings"] if f["risk_level"] != "not_applicable"}
        theirs = {f["category_id"]: f for f in other["findings"] if f["risk_level"] != "not_applicable"}

        for category_id in mine.keys() & theirs.keys():

            a, b = mine[category_id], theirs[category_id]
            compared += 1

            if a["favours"].lower() != b["favours"].lower():
                continue

            agree += 1
            favoured = a["favours"].lower()

            # The favoured party's risk must not be higher than the other party's
            if favoured == party.lower():
                consistent += RISK_ORDER[a["risk_level"]] >= RISK_ORDER[b["risk_level"]]
            elif favoured == row["other"].lower():
                consistent += RISK_ORDER[b["risk_level"]] >= RISK_ORDER[a["risk_level"]]
            else:
                # "Balanced": the two sides should be no more than one level apart
                consistent += abs(RISK_ORDER[a["risk_level"]] - RISK_ORDER[b["risk_level"]]) <= 1

    contracts = len({title for title, _ in runs})
    print(f"\nConsistency ({contracts} contracts judged for both parties, {compared} clauses):")
    print(f"  both runs agree who the clause favours   {agree / compared:.1%}")
    print(f"  risk levels consistent with that         {consistent / agree:.1%}")


def report():

    detection = read_rows(DETECTION_PATH)
    consistency = [row for row in read_rows(CONSISTENCY_PATH) if not row.get("skip")]

    if detection:
        detection_report(detection)
        quote_report(
            [c["llm"] for row in detection for c in row["categories"].values() if c["llm"]], "neutral, detection run"
        )

    if consistency:
        quote_report([f for row in consistency for f in row["findings"]], "one side, consistency run")
        consistency_report(consistency)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N test contracts")
    parser.add_argument("--consistency", type=int, default=10, help="contracts to judge for both parties")
    parser.add_argument("--from-results", action="store_true", help="recompute the numbers without calling the LLM")
    parser.add_argument("--wait", action="store_true", help="on the daily limit, sleep until it frees up and continue")
    args = parser.parse_args()

    if not args.from_results:

        logging.basicConfig(level=logging.WARNING, format="%(name)s: %(message)s")
        logging.getLogger("src.parser").setLevel(logging.ERROR)

        with open(CUAD_PATH, encoding="utf-8") as f:
            documents = sorted(
                (d for d in json.load(f)["data"] if split_for(d["title"]) == "test"), key=lambda d: d["title"]
            )[: args.limit]

        embedder = Embedder()
        vectordb = VectorDB()
        retriever = Retriever(embedder, vectordb, reranker=Reranker())
        llm = GroqLLM()

        index_contracts(documents, embedder, vectordb)

        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

        # Both runs skip what is already saved, so after a limit they simply start again
        while True:
            try:
                print("Detection run...")
                run_detection(documents, labels, load_kb(), retriever, llm)
                print("Consistency run...")
                run_consistency(documents, load_kb(), retriever, llm, args.consistency)
                break
            except RateLimited as error:
                if not args.wait:
                    print(f"\nStopped by a rate limit ({error}).\nProgress is saved; run the same command again later to continue.")
                    return

                seconds = wait_seconds(error)
                print(f"  rate limited; waiting {seconds / 60:.0f} min ({time.strftime('%H:%M')})", flush=True)
                time.sleep(seconds)

        print(f"\nLLM usage this run: {llm.usage}")

    report()


if __name__ == "__main__":
    main()
