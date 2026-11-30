"""
Step 5: an LLM judges each risk the retriever found, from the point of view
of the party the user represents, and every quote it gives is checked
against the contract text.
"""

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache" / "analysis"

# Bump when the prompt or schema changes, so cached analyses are not reused
PROMPT_VERSION = 3

# Rough input budget per request, kept well under the free tier's
# 8,000 tokens per minute (the reply and reasoning need room too)
MAX_INPUT_TOKENS = 4000

PREAMBLE_CHARS = 4000

RISK_ORDER = {"high": 0, "medium": 1, "low": 2, "not_applicable": 3}

NEUTRAL = "neutral"


# ---------------------------------------
# Schemas the LLM must answer in
# ---------------------------------------


class Party(BaseModel):
    name: str = Field(description="Legal name as written, e.g. 'NovaTech Solutions Ltd'")
    role: str = Field(description="Defined role, e.g. 'Supplier', 'Client', 'Licensee'")


class PartyList(BaseModel):
    parties: list[Party]


class Assessment(BaseModel):
    category_id: str
    chunk_id: str = Field(description="ID of the clause the assessment is about")
    risk_level: Literal["high", "medium", "low", "not_applicable"]
    favours: str = Field(description="Role of the party the clause favours, or 'Balanced'")
    quote: str = Field(description="Exact words copied from the clause; empty if not_applicable")
    explanation: str
    suggested_rewrite: str = Field(description="Fairer wording; empty if low or not_applicable")


class AssessmentList(BaseModel):
    assessments: list[Assessment]


@dataclass
class Finding:
    """
    One risk category's verdict, with the clause it is about.
    """

    category_id: str
    name: str
    risk_level: str
    favours: str
    quote: str
    quote_verified: bool
    explanation: str
    suggested_rewrite: str
    chunk_id: str
    clause_number: str
    heading: str
    page: int
    clause_text: str
    # True if the first answer was missing or its quote failed the check
    retried: bool = False


# ---------------------------------------
# Quote check
# ---------------------------------------

CHARACTER_MAP = str.maketrans(
    {
        "‘": "'", "’": "'", "“": '"', "”": '"',
        # Hyphens and dashes, including the non-breaking hyphen the model likes to emit
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    }
)

# "..." between pieces of a shortened quote (NFKC turns "…" into "...")
ELLIPSIS_PATTERN = re.compile(r"\s*\.\.\.\s*")

MIN_PIECE_CHARS = 10


def normalise(text):
    """
    Lower case, plain quotes and dashes, single spaces. NFKC turns non-breaking
    and narrow spaces into normal ones.
    """

    text = unicodedata.normalize("NFKC", text).translate(CHARACTER_MAP)

    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in_text(quote, text):
    """
    True if the quote is copied from the text. A quote shortened with "..."
    passes only if every piece is in the text, in order.
    """

    text = normalise(text)
    pieces = [p.strip(" .") for p in ELLIPSIS_PATTERN.split(normalise(quote))]
    pieces = [p for p in pieces if p]

    if not pieces or (len(pieces) > 1 and any(len(p) < MIN_PIECE_CHARS for p in pieces)):
        return False

    position = 0

    for piece in pieces:

        position = text.find(piece, position)

        if position < 0:
            return False

        position += len(piece)

    return True


# ---------------------------------------
# Parties
# ---------------------------------------

PARTIES_PROMPT = """List the parties to this contract from its opening text.
For each party give its legal name as written and the role the contract defines for it
(for example "Supplier", "Client", "Licensor", "Employee"). If no role is defined, use a
short description such as "Company". Return only the parties that sign the contract."""


def find_parties(llm, preamble):

    reply = llm.complete_json(
        [
            {"role": "system", "content": PARTIES_PROMPT},
            {"role": "user", "content": preamble[:PREAMBLE_CHARS]},
        ],
        PartyList,
        "parties",
    )

    return PartyList(**reply).parties


def preamble_text(clauses):
    """
    The contract's opening text, where the parties are named.
    """

    if clauses and clauses[0]["heading"] == "PREAMBLE":
        return clauses[0]["content"]

    return " ".join(c["content"] for c in clauses)[:PREAMBLE_CHARS]


# ---------------------------------------
# Risk judgment
# ---------------------------------------

SYSTEM_PROMPT = """You are an experienced commercial contract lawyer reviewing a contract {perspective}.

You are given risk categories. Each comes with guidance (why it is risky, red flags, what a
balanced clause looks like) and one or two clauses from the contract that a search matched to it.
For every category return exactly one assessment:

- chunk_id: the clause that best matches the category.
- risk_level, judged {judged_for}:
  - high: clearly one-sided {against}, or a red flag with serious consequences
  - medium: some imbalance, or a protection is missing or weak
  - low: balanced, or favours {favours_you}
  - not_applicable: none of the given clauses is actually about this category. A clause that is
    about the category but favours {favours_you} is "low", not "not_applicable".
- favours: the role of the party the clause favours, or "Balanced".
- quote: the few words that show the point (ideally under 25), copied character for character
  from the chosen clause. Never paraphrase. If you must skip words, mark the gap with "...".
  Empty if not_applicable.
- explanation: one or two plain-English sentences specific to this clause (name the amounts,
  periods and parties involved).
- suggested_rewrite: replacement wording for the problem part, following the balanced version.
  Empty if risk_level is low or not_applicable.

Judge only from the clause text given. Do not assume terms that are not there."""


def system_prompt(party):

    if party == NEUTRAL:
        return SYSTEM_PROMPT.format(
            perspective="neutrally, without taking either side",
            judged_for="by how one-sided the clause is",
            against="against either party",
            favours_you="neither party",
        )

    return SYSTEM_PROMPT.format(
        perspective=f"for {party}. Every judgment is about the risk to {party}",
        judged_for=f"as the risk to {party}",
        against=f"against {party}",
        favours_you=party,
    )


def category_block(category, clauses):

    lines = [
        f"## Category {category.id}: {category.name}",
        f"Why it is risky: {category.why_risky}",
        "Red flags:",
        *(f"- {flag}" for flag in category.red_flags),
        f"Balanced version: {category.balanced_version}",
        "Clauses:",
    ]

    for clause in clauses:
        metadata = clause["metadata"]
        number = metadata["sub_clause_number"] or metadata["clause_number"] or "-"
        lines.append(f"[{clause['id']}] clause {number} ({metadata['heading']}): {clause['text']}")

    return "\n".join(lines)


def estimate_tokens(text):

    return len(text) // 4


def batches(items, max_tokens=MAX_INPUT_TOKENS):
    """
    Groups (category, clauses) items into requests that fit the token budget.
    """

    batch, size = [], estimate_tokens(SYSTEM_PROMPT)

    for item in items:

        tokens = estimate_tokens(category_block(*item))

        if batch and size + tokens > max_tokens:
            yield batch
            batch, size = [], estimate_tokens(SYSTEM_PROMPT)

        batch.append(item)
        size += tokens

    if batch:
        yield batch


def ask(llm, batch, party, note=""):
    """
    One request for a batch of categories; returns {category_id: Assessment}.
    """

    blocks = "\n\n".join(category_block(*item) for item in batch)

    reply = llm.complete_json(
        [
            {"role": "system", "content": system_prompt(party)},
            {"role": "user", "content": (note + "\n\n" if note else "") + blocks},
        ],
        AssessmentList,
        "risk_assessments",
    )

    return {a.category_id: a for a in AssessmentList(**reply).assessments}


def to_finding(category, clauses, assessment, quote_verified, retried):

    by_id = {c["id"]: c for c in clauses}

    # Fall back to the retriever's top clause if the model names an unknown chunk
    clause = by_id.get(assessment.chunk_id, clauses[0])
    metadata = clause["metadata"]

    return Finding(
        category_id=category.id,
        name=category.name,
        risk_level=assessment.risk_level,
        favours=assessment.favours,
        quote=assessment.quote if quote_verified else "",
        quote_verified=quote_verified,
        explanation=assessment.explanation,
        suggested_rewrite=assessment.suggested_rewrite,
        chunk_id=clause["id"],
        clause_number=metadata["sub_clause_number"] or metadata["clause_number"] or "-",
        heading=metadata["heading"],
        page=metadata["page"],
        clause_text=clause["text"],
        retried=retried,
    )


def problem(item, assessment):
    """
    Why an assessment needs asking again, or None if it is usable.
    """

    category, clauses = item

    if assessment is None:
        return f"category {category.id} was missing from your answer"

    if assessment.risk_level == "not_applicable":
        return None

    clause = next((c for c in clauses if c["id"] == assessment.chunk_id), None)

    if clause is None:
        return f"category {category.id}: chunk_id {assessment.chunk_id!r} is not one of the given clauses"

    if not quote_in_text(assessment.quote, clause["text"]):
        return f"category {category.id}: the quote {assessment.quote!r} is not in clause [{clause['id']}] word for word"

    return None


def analyse(llm, results, categories, party):
    """
    Judges every found risk (CategoryResult with present=True) for `party`
    (a role such as "Client", or NEUTRAL). Assessments that are missing or
    quote text that is not in the clause are asked again once; a quote that
    still fails is dropped and the finding marked unverified.
    """

    categories_by_id = {c.id: c for c in categories}
    items = [(categories_by_id[r.category_id], r.clauses) for r in results if r.present and r.clauses]

    assessments = {}
    for batch in batches(items):
        assessments.update(ask(llm, batch, party))

    retry = [(item, problem(item, assessments.get(item[0].id))) for item in items]
    retry = [(item, reason) for item, reason in retry if reason]

    if retry:
        logger.info("asking again for %d categories", len(retry))
        note = "Your previous answer had problems; fix them:\n" + "\n".join(f"- {reason}" for _, reason in retry)
        assessments.update(ask(llm, [item for item, _ in retry], party, note))

    retried_ids = {item[0].id for item, _ in retry}
    findings = []

    for item in items:

        category, clauses = item
        assessment = assessments.get(category.id)

        if assessment is None:
            logger.warning("no assessment for %s", category.id)
            continue

        findings.append(
            to_finding(category, clauses, assessment, problem(item, assessment) is None, category.id in retried_ids)
        )

    return sorted(findings, key=lambda f: RISK_ORDER[f.risk_level])


# ---------------------------------------
# Cache (one file per contract, party and model)
# ---------------------------------------


def cache_path(doc_id, party, model, cache_dir=CACHE_DIR):

    key = hashlib.sha256(f"{doc_id}|{party}|{model}|{PROMPT_VERSION}".encode("utf-8")).hexdigest()[:16]

    return Path(cache_dir) / f"{doc_id}_{key}.json"


def load_cached(path):

    try:
        return [Finding(**f) for f in json.loads(Path(path).read_text(encoding="utf-8"))]
    except FileNotFoundError:
        return None


def save_cached(path, findings):

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(f) for f in findings], indent=1), encoding="utf-8")
