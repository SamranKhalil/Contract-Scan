import json
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from src.chunker import CLAUSE_TYPE_PATTERNS

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "risk_kb.json"

# Clause types the chunker can assign, used to check the KB's clause_types
KNOWN_CLAUSE_TYPES = {clause_type for _, clause_type in CLAUSE_TYPE_PATTERNS}


class RiskCategory(BaseModel):
    """
    One risk the scanner checks every contract for.

    search_queries drive retrieval (step 4), why_risky / balanced_version /
    red_flags go into the LLM prompt (step 5), and cuad_category links the
    entry to the CUAD labels for evaluation (step 6).
    """

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    name: str
    cuad_category: str
    clause_types: list[str] = Field(min_length=1)
    why_risky: str = Field(min_length=50)
    balanced_version: str = Field(min_length=30)
    red_flags: list[str] = Field(min_length=2)
    search_queries: list[str] = Field(min_length=2)

    @field_validator("clause_types")
    @classmethod
    def check_clause_types(cls, clause_types):

        unknown = set(clause_types) - KNOWN_CLAUSE_TYPES

        if unknown:
            raise ValueError(f"unknown clause types {sorted(unknown)}; expected one of {sorted(KNOWN_CLAUSE_TYPES)}")

        return clause_types


def load_kb(path=DEFAULT_PATH):
    """
    Loads and validates the risk knowledge base.
    """

    with open(path, encoding="utf-8") as f:
        categories = [RiskCategory(**entry) for entry in json.load(f)]

    for field in ("id", "cuad_category"):

        values = [getattr(c, field) for c in categories]
        duplicates = {v for v in values if values.count(v) > 1}

        if duplicates:
            raise ValueError(f"duplicate {field} in {path}: {sorted(duplicates)}")

    return categories


def kb_text(category):
    """
    The text embedded for a category in the risk_kb collection.
    """

    return "\n".join([category.name, category.why_risky, *category.red_flags])
