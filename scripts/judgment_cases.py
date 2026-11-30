"""
Hand-labelled check of the LLM's judgments (risk level and explanation).

1. sample: picks cases from the consistency run (clauses judged for a named
   party), spread across categories and both sides, and writes
   data/eval/judgment_cases.json plus a review sheet,
   data/eval/judgment_review.csv. The sheet shows the clause, the party and the
   LLM's explanation, but not the LLM's risk level, so labels are not
   anchored to it.
2. A draft label is written into the sheet for every case; a human reviews
   each row, overrides where they disagree, and sets reviewed = yes.
3. score: compares the LLM with the reviewed labels.

Run from the project root:
    python scripts/judgment_cases.py sample
    python scripts/judgment_cases.py score
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_llm import CONSISTENCY_PATH, read_rows  # noqa: E402

CASES_PATH = ROOT / "data" / "eval" / "judgment_cases.json"
REVIEW_PATH = ROOT / "data" / "eval" / "judgment_review.csv"

LEVELS = ["low", "medium", "high"]

REVIEW_COLUMNS = [
    "id",
    "category",
    "party",
    "other_party",
    "clause",
    "llm_explanation",
    "draft_risk",
    "draft_explanation_correct",
    "draft_reason",
    "your_risk",
    "your_explanation_correct",
    "reviewed",
    "notes",
]


def sample(n):
    """
    Round-robin over categories so every category is represented, taking
    each category's cases in alternating party order.
    """

    by_category = defaultdict(list)

    for row in read_rows(CONSISTENCY_PATH):
        for f in row.get("findings", []):
            if f["risk_level"] != "not_applicable":
                by_category[f["category_id"]].append({**f, "title": row["title"], "party": row["party"], "other_party": row["other"]})

    # Deterministic order: alternate parties within each category
    for category_id, findings in by_category.items():
        findings.sort(key=lambda f: (f["title"], f["party"]))

    cases = []
    for group in zip_longest(*by_category.values()):
        cases += [f for f in group if f is not None]

    cases = cases[:n]

    for i, case in enumerate(cases, 1):
        case["id"] = f"J{i:02d}"

    CASES_PATH.write_text(json.dumps(cases, indent=1), encoding="utf-8")

    with open(REVIEW_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for case in cases:
            writer.writerow(
                {
                    "id": case["id"],
                    "category": case["name"],
                    "party": case["party"],
                    "other_party": case["other_party"],
                    "clause": case["clause_text"],
                    "llm_explanation": case["explanation"],
                }
            )

    print(f"Wrote {len(cases)} cases from {len(by_category)} categories to {REVIEW_PATH}")
    print(Counter(case["name"] for case in cases))


def final_labels():
    """
    Reviewed rows only; the reviewer's value wins over the draft.
    """

    with open(REVIEW_PATH, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    labels = {}

    for row in rows:
        if row["reviewed"].strip().lower() != "yes":
            continue

        risk = (row["your_risk"] or row["draft_risk"]).strip().lower()
        correct = (row["your_explanation_correct"] or row["draft_explanation_correct"]).strip().lower()

        if risk not in LEVELS or correct not in ("yes", "no"):
            raise ValueError(f"{row['id']}: risk must be one of {LEVELS} and explanation_correct yes/no")

        labels[row["id"]] = {"risk": risk, "explanation_correct": correct == "yes", "changed": bool(row["your_risk"] or row["your_explanation_correct"])}

    return labels, len(rows)


def score():

    cases = {c["id"]: c for c in json.loads(CASES_PATH.read_text(encoding="utf-8"))}
    labels, total = final_labels()

    if not labels:
        print(f"No reviewed rows yet in {REVIEW_PATH} (set reviewed = yes on each row you have checked).")
        return

    pairs = [(cases[i]["risk_level"], label["risk"]) for i, label in labels.items()]
    distance = [abs(LEVELS.index(llm) - LEVELS.index(gold)) for llm, gold in pairs]
    gold_high = [llm for llm, gold in pairs if gold == "high"]
    llm_high = [gold for llm, gold in pairs if llm == "high"]

    print(f"Judgments: {len(labels)} reviewed of {total} cases ({sum(l['changed'] for l in labels.values())} draft labels changed by the reviewer)\n")
    print(f"  risk level exact match           {sum(d == 0 for d in distance) / len(pairs):.1%}")
    print(f"  within one level                 {sum(d <= 1 for d in distance) / len(pairs):.1%}")

    if gold_high:
        print(f"  high risks rated high (recall)   {sum(l == 'high' for l in gold_high) / len(gold_high):.1%}  ({len(gold_high)} cases)")
    if llm_high:
        print(f"  rated high that are high         {sum(g == 'high' for g in llm_high) / len(llm_high):.1%}  ({len(llm_high)} cases)")

    print(f"  explanations factually correct   {sum(l['explanation_correct'] for l in labels.values()) / len(labels):.1%}")

    print("\n  confusion (rows: label, columns: LLM)")
    print("  " + " " * 8 + "".join(f"{level:>8}" for level in LEVELS))
    for gold in LEVELS:
        print("  " + f"{gold:<8}" + "".join(f"{sum(1 for l, g in pairs if g == gold and l == llm):>8}" for llm in LEVELS))


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["sample", "score"])
    parser.add_argument("-n", type=int, default=40)
    args = parser.parse_args()

    sample(args.n) if args.command == "sample" else score()


if __name__ == "__main__":
    main()
