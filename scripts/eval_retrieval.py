"""
Evaluates per-category retrieval on the CUAD test split, with and without
the cross-encoder reranker, and tunes the present / absent threshold.

Run from the project root:
    python scripts/eval_retrieval.py
    python scripts/eval_retrieval.py --limit 20     # quick run on 20 contracts
    python scripts/eval_retrieval.py --from-results # re-tune without rescoring

Uses CUAD's plain text, because only the text has character offsets that
line up with the labelled spans.
"""

import argparse
import hashlib
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.chunker import create_chunks  # noqa: E402
from src.embedder import Embedder  # noqa: E402
from src.knowledge_base import load_kb  # noqa: E402
from src.parser import parse_text  # noqa: E402
from src.retriever import THRESHOLD_PATH, Reranker, Retriever  # noqa: E402
from src.vectordb import VectorDB  # noqa: E402

CUAD_PATH = ROOT / "data" / "CUAD" / "test.json"
LABELS_PATH = ROOT / "data" / "eval" / "labels.json"
RESULTS_PATH = ROOT / "data" / "eval" / "retrieval_results.json"
EVAL_COLLECTION = "cuad_eval"

MODES = ["dense", "rerank"]


def doc_id_for(title):

    return hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]


def split_for(title):
    """
    Deterministic 50/50 split: thresholds are tuned on "tune" and reported on "test".
    """

    return "tune" if int(hashlib.md5(title.encode("utf-8")).hexdigest(), 16) % 2 == 0 else "test"


def index_contracts(documents, embedder, vectordb):
    """
    Parses, chunks and embeds each contract once; later runs reuse the collection.
    """

    collection = vectordb.get_collection(EVAL_COLLECTION)

    for i, document in enumerate(documents, 1):

        doc_id = doc_id_for(document["title"])

        if vectordb.has_document(collection, doc_id):
            continue

        print(f"  indexing {i}/{len(documents)}: {document['title'][:60]}", flush=True)
        clauses = parse_text(document["paragraphs"][0]["context"])
        chunks = create_chunks(clauses, doc_id, embedder)
        vectordb.add_chunks(collection, chunks, embedder.embed_texts([c["embed_text"] for c in chunks]))

    return collection


def overlaps(metadata, spans):

    return metadata["start"] >= 0 and any(
        metadata["start"] < span["end"] and metadata["end"] > span["start"] for span in spans
    )


def first_hit_rank(ranked, spans):
    """
    1-based rank of the first chunk that overlaps a labelled span, or None.
    """

    for rank, result in enumerate(ranked, 1):
        if overlaps(result["metadata"], spans):
            return rank

    return None


def score_contracts(documents, labels, categories, retriever):
    """
    For every (contract, category), records the top score and the rank of the
    first correct chunk, for dense search and for dense + rerank.
    """

    labels_by_key = {(l["title"], l["category"]): l for l in labels}
    collection = retriever.vectordb.get_collection(EVAL_COLLECTION)
    rows = []

    for i, document in enumerate(documents, 1):

        title = document["title"]
        doc_id = doc_id_for(title)
        print(f"  scoring {i}/{len(documents)}: {title[:60]}", flush=True)

        for category in categories:

            label = labels_by_key[(title, category.cuad_category)]
            dense = retriever.dense_candidates(category, collection, doc_id)
            reranked = retriever.rerank(category, [dict(c) for c in dense]) if dense else []

            row = {
                "title": title,
                "split": split_for(title),
                "category": category.cuad_category,
                "present": label["present"],
            }

            for mode, ranked in (("dense", dense), ("rerank", reranked)):
                row[f"{mode}_top_score"] = ranked[0]["score"] if ranked else 0.0
                row[f"{mode}_rank"] = first_hit_rank(ranked, label["spans"]) if label["present"] else None

            rows.append(row)

    return rows


def ranking_metrics(rows, mode):
    """
    Hit@1, Hit@3 and MRR over the (contract, category) pairs that are present.
    """

    present = [r for r in rows if r["present"]]
    ranks = [r[f"{mode}_rank"] for r in present]
    n = len(present) or 1

    return {
        "n": len(present),
        "hit@1": sum(1 for r in ranks if r and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def detection_metrics(rows, mode, thresholds):
    """
    thresholds: {"default": t, "<cuad_category>": t, ...}
    """

    def flagged(r):
        return r[f"{mode}_top_score"] >= thresholds.get(r["category"], thresholds["default"])

    tp = sum(1 for r in rows if r["present"] and flagged(r))
    fp = sum(1 for r in rows if not r["present"] and flagged(r))
    fn = sum(1 for r in rows if r["present"] and not flagged(r))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def youden_j(rows, mode, threshold):
    """
    True positive rate minus false positive rate. Unlike F1, it can't be won by
    flagging everything when a category is present in most contracts.
    """

    present = [r[f"{mode}_top_score"] for r in rows if r["present"]]
    absent = [r[f"{mode}_top_score"] for r in rows if not r["present"]]

    tpr = sum(s >= threshold for s in present) / (len(present) or 1)
    fpr = sum(s >= threshold for s in absent) / (len(absent) or 1)

    return tpr - fpr


def tune_threshold(rows, mode):
    """
    The threshold (0.00-1.00) with the best Youden's J; ties go to the stricter one.
    """

    candidates = [t / 100 for t in range(101)]

    return max(candidates, key=lambda t: (youden_j(rows, mode, t), t))


def tune_thresholds(rows, mode):
    """
    One global threshold plus one per category. Categories score on very
    different scales (governing law clauses score near 1.0, exclusivity
    rarely does), so a single cut-off misses some and over-flags others.
    """

    thresholds = {"default": tune_threshold(rows, mode)}

    for category in sorted({r["category"] for r in rows}):
        thresholds[category] = tune_threshold([r for r in rows if r["category"] == category], mode)

    return thresholds


def print_report(rows, thresholds):

    test = [r for r in rows if r["split"] == "test"]

    print(f"\nContracts: {len({r['title'] for r in rows})} "
          f"(tune {len({r['title'] for r in rows}) - len({r['title'] for r in test})}, "
          f"test {len({r['title'] for r in test})})")

    print("\nRanking (all contracts, categories that are present):")
    print(f"  {'mode':<8} {'n':>5} {'hit@1':>7} {'hit@3':>7} {'mrr':>6}")

    for mode in MODES:
        m = ranking_metrics(rows, mode)
        print(f"  {mode:<8} {m['n']:>5} {m['hit@1']:>7.1%} {m['hit@3']:>7.1%} {m['mrr']:>6.3f}")

    print("\nDetection (thresholds tuned on the tune half, scored on the test half):")
    print(f"  {'mode':<8} {'thresholds':<14} {'precision':>10} {'recall':>7} {'f1':>6}")

    for mode in MODES:
        for label, mode_thresholds in (
            (f"global {thresholds[mode]['default']:.2f}", {"default": thresholds[mode]["default"]}),
            ("per category", thresholds[mode]),
        ):
            m = detection_metrics(test, mode, mode_thresholds)
            print(f"  {mode:<8} {label:<14} {m['precision']:>10.1%} {m['recall']:>7.1%} {m['f1']:>6.1%}")

    print("\nPer category (reranked; hit@3 on all contracts, F1 on the test half):")
    print(f"  {'category':<34} {'present':>7} {'hit@3':>7} {'thresh':>7} {'f1':>6}")

    by_category = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r)

    for category, category_rows in by_category.items():
        ranking = ranking_metrics(category_rows, "rerank")
        detection = detection_metrics([r for r in category_rows if r["split"] == "test"], "rerank", thresholds["rerank"])
        print(
            f"  {category:<34} {ranking['n']:>7} {ranking['hit@3']:>7.1%} "
            f"{thresholds['rerank'][category]:>7.2f} {detection['f1']:>6.1%}"
        )


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first N contracts")
    parser.add_argument(
        "--from-results", action="store_true", help="re-tune from the saved scores instead of rescoring"
    )
    args = parser.parse_args()

    if args.from_results:
        rows = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        with open(CUAD_PATH, encoding="utf-8") as f:
            documents = json.load(f)["data"][: args.limit]

        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        categories = load_kb()

        # Parser fallback warnings are expected on CUAD; check_parser.py reports them
        logging.getLogger("src.parser").setLevel(logging.ERROR)

        embedder = Embedder()
        vectordb = VectorDB()
        retriever = Retriever(embedder, vectordb, reranker=Reranker())

        print("Indexing contracts...")
        index_contracts(documents, embedder, vectordb)

        print("Scoring...")
        rows = score_contracts(documents, labels, categories, retriever)
        RESULTS_PATH.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    tune = [r for r in rows if r["split"] == "tune"]
    thresholds = {mode: tune_thresholds(tune, mode) for mode in MODES}

    print_report(rows, thresholds)

    # Only a full run may overwrite the threshold the app uses
    if args.limit is None:
        THRESHOLD_PATH.write_text(json.dumps(thresholds, indent=1), encoding="utf-8")
        print(f"\nSaved thresholds to {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()
