import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from sentence_transformers import CrossEncoder

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Written by scripts/eval_retrieval.py after tuning on CUAD
THRESHOLD_PATH = Path(__file__).resolve().parent.parent / "data" / "eval" / "threshold.json"

# Used until a tuned threshold exists
FALLBACK_THRESHOLDS = {"dense": 0.5, "rerank": 0.5}


def load_thresholds(mode):
    """
    {"default": t, "<cuad_category>": t, ...}. Categories score on very
    different scales, so each gets its own threshold where one was tuned.
    """

    try:
        return json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))[mode]
    except (FileNotFoundError, KeyError):
        return {"default": FALLBACK_THRESHOLDS[mode]}


class Reranker:
    """
    Cross-encoder that scores a (query, clause) pair by reading both together,
    which is more accurate than comparing two separately computed embeddings
    but too slow to run over every chunk of a contract.
    """

    def __init__(self, model_name=DEFAULT_RERANKER):

        self.model = CrossEncoder(model_name)

    def score(self, pairs):
        """
        Returns a 0-1 relevance score per (query, text) pair.
        """

        if not pairs:
            return []

        logits = self.model.predict(pairs, show_progress_bar=False)

        return [1 / (1 + math.exp(-float(logit))) for logit in logits]


@dataclass
class CategoryResult:

    category_id: str
    name: str
    present: bool
    top_score: float
    # Best clauses first: {id, text, metadata, dense_score, rerank_score, score}
    clauses: list = field(default_factory=list)


def chunk_text(result):
    """
    Heading + clause text, the same text the chunk was embedded with.
    """

    return f"{result['metadata']['heading']}\n{result['text']}"


class Retriever:
    """
    Finds the clauses in one contract that match each risk category:

    1. dense search with every search query of the category (fast)
    2. rerank the merged candidates with a cross-encoder (accurate), unless
       reranker is None
    3. keep the best `keep` clauses; the category is present when the top
       score clears that category's threshold
    """

    def __init__(self, embedder, vectordb, reranker=None, candidates=20, keep=2, threshold=None):

        self.embedder = embedder
        self.vectordb = vectordb
        self.reranker = reranker
        self.candidates = candidates
        self.keep = keep
        self.mode = "rerank" if reranker else "dense"
        # A number passed in overrides the tuned thresholds for every category
        self.thresholds = load_thresholds(self.mode) if threshold is None else {"default": threshold}
        self._query_embeddings = {}

    def threshold_for(self, category):

        return self.thresholds.get(category.cuad_category, self.thresholds["default"])

    def dense_candidates(self, category, collection, doc_id):
        """
        Runs every search query of a category and keeps each chunk's best score.
        """

        best = {}

        for query in category.search_queries:

            # The same 45 queries run against every contract, so embed each once
            if query not in self._query_embeddings:
                self._query_embeddings[query] = self.embedder.embed_query(query)

            results = self.vectordb.search(
                collection, self._query_embeddings[query], top_k=self.candidates, doc_id=doc_id
            )

            for result in results:
                if result["id"] not in best or result["score"] > best[result["id"]]["score"]:
                    best[result["id"]] = result

        ranked = sorted(best.values(), key=lambda r: r["score"], reverse=True)[: self.candidates]

        for result in ranked:
            result["dense_score"] = result["score"]
            result["rerank_score"] = None

        return ranked

    def rerank(self, category, candidates):
        """
        Scores each candidate against every query; a candidate keeps its best score.
        """

        queries = category.search_queries
        pairs = [(query, chunk_text(c)) for c in candidates for query in queries]
        scores = self.reranker.score(pairs)

        for i, candidate in enumerate(candidates):
            candidate["rerank_score"] = max(scores[i * len(queries) : (i + 1) * len(queries)])
            candidate["score"] = candidate["rerank_score"]

        return sorted(candidates, key=lambda c: c["score"], reverse=True)

    def ranked(self, category, collection, doc_id):
        """
        All candidates, best first (used by the evaluation).
        """

        candidates = self.dense_candidates(category, collection, doc_id)

        if self.reranker and candidates:
            candidates = self.rerank(category, candidates)

        return candidates

    def retrieve(self, category, collection, doc_id):

        candidates = self.ranked(category, collection, doc_id)
        top_score = candidates[0]["score"] if candidates else 0.0

        return CategoryResult(
            category_id=category.id,
            name=category.name,
            present=top_score >= self.threshold_for(category),
            top_score=top_score,
            clauses=candidates[: self.keep],
        )

    def scan(self, categories, collection, doc_id):

        return [self.retrieve(category, collection, doc_id) for category in categories]
