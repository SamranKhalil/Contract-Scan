"""
Builds data/eval/labels.json from the CUAD test split.

One entry per (contract, category), including categories a contract does
not contain, which are needed later to measure detection accuracy.

Run from the project root:
    python scripts/build_eval_set.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# CUAD categories that map to contract risks
CATEGORIES = [
    "Cap On Liability",
    "Uncapped Liability",
    "Termination For Convenience",
    "Non-Compete",
    "Ip Ownership Assignment",
    "Anti-Assignment",
    "Change Of Control",
    "Exclusivity",
    "Audit Rights",
    "Insurance",
    "Renewal Term",
    "Liquidated Damages",
    "No-Solicit Of Employees",
    "Irrevocable Or Perpetual License",
    "Governing Law",
]


def load_cuad(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)["data"]


def build_labels(documents):

    labels = []

    for document in documents:

        paragraph = document["paragraphs"][0]
        context = paragraph["context"]

        for qa in paragraph["qas"]:

            category = qa["id"].split("__")[-1]

            if category not in CATEGORIES:
                continue

            spans = []
            seen = set()

            for answer in qa["answers"]:

                start = answer["answer_start"]
                end = start + len(answer["text"])

                if (start, end) in seen:
                    continue

                seen.add((start, end))

                # CUAD offsets should point at the answer text exactly
                assert context[start:end] == answer["text"], qa["id"]

                spans.append({"text": answer["text"], "start": start, "end": end})

            labels.append(
                {
                    "title": document["title"],
                    "category": category,
                    "present": bool(spans),
                    "spans": sorted(spans, key=lambda s: s["start"]),
                }
            )

    return labels


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--cuad", default=ROOT / "data" / "CUAD" / "test.json")
    parser.add_argument("--out", default=ROOT / "data" / "eval" / "labels.json")
    args = parser.parse_args()

    documents = load_cuad(args.cuad)
    labels = build_labels(documents)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")

    present = Counter(l["category"] for l in labels if l["present"])

    print(f"{len(documents)} contracts, {len(labels)} labels -> {out}")
    print(f"{'category':<35} present  absent")

    for category in CATEGORIES:
        print(f"{category:<35} {present[category]:>7}  {len(documents) - present[category]:>6}")


if __name__ == "__main__":
    main()
