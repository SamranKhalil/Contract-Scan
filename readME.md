# ContractScan

Upload a contract PDF, split it into clauses, embed them and search them. The end goal is flagging risky clauses with an LLM that cites the exact contract text.

## How to run

From the project root (imports use `from src...`):

```
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python tests/smoke_test.py
streamlit run main.py
```

The first run downloads the embedding model (all-MiniLM-L6-v2), so it needs internet.

## Pipeline so far

1. **Parse** (`src/parser.py`): reads the PDF line by line with PyMuPDF (or plain text with `parse_text`), merges text on the same visual row, removes running headers/footers and page markers, and detects top-level headings ("1. Title", "1 Title", "Clause 1", "ARTICLE II", "ARTICLE ONE", "Section 3", Roman "IV.", Schedule/Annex/Appendix). Headings must follow in number order, which filters out numbered list items, and a table of contents is recognised and skipped. Lines are grouped into clauses and sub-clauses (6.1, Section 2.01...), with fallbacks when a contract numbers only its sub-clauses or has no numbering at all.
2. **Chunk** (`src/chunker.py`): one chunk per sub-clause, split further by sentence/word if it exceeds the embedding model's own token limit. The heading is prepended to the text that gets embedded; the raw text is kept for citation. Chunk IDs are `{doc_id}_0001`, where `doc_id` is a hash of the PDF.
3. **Embed** (`src/embedder.py`): sentence-transformers, normalised embeddings, warns if anything would be truncated.
4. **Store and search** (`src/vectordb.py`): ChromaDB with cosine distance; search is filtered by `doc_id` and returns `{id, text, metadata, score}`. An already-indexed PDF is not embedded again.

## Testing on CUAD

[CUAD v1](https://www.atticusprojectai.org/cuad) (Atticus Project, CC BY 4.0) is 510 commercial contracts in which lawyers labelled 41 clause types. `data/CUAD/` is git-ignored; to recreate it:

- `test.json` and `category_descriptions.csv` from `data.zip` in [github.com/TheAtticusProject/cuad](https://github.com/TheAtticusProject/cuad)
- PDFs from `CUAD_v1.zip` on [Zenodo](https://zenodo.org/records/4595826) (`full_contract_pdf/`). The 27 used here are one per contract type plus five hard cases, copied into `data/CUAD/pdfs/`.

```
python scripts/build_eval_set.py
python scripts/check_parser.py --cuad data/CUAD/test.json --labels data/eval/labels.json
python scripts/check_parser.py --pdfs data/CUAD/pdfs
python scripts/check_parser.py --cuad data/CUAD/test.json --show "SUCAMPO"
```

`build_eval_set.py` writes `data/eval/labels.json`: for the 102 test-split contracts and 15 risk categories, whether each category is present and the exact labelled spans (1,530 labels, 979 spans).

`parse_text()` parses CUAD's plain text, and every chunk keeps `start` / `end` offsets into the source, so labelled spans can be matched to chunks exactly.

Results:

| Check | Result |
|---|---|
| CUAD PDFs parsed without warnings (enough headings, preamble under 40%, no clause over 50%) | 25 / 27 (93%) |
| CUAD test-split texts parsed without warnings | 90 / 102 (88%) |
| Labelled spans inside a single chunk | 934 / 979 (95%) |
| Labelled spans of 200 tokens or fewer inside a single chunk | 924 / 940 (98%) |
| Labelled spans lost (in no chunk) | 0 |

About half of the 12 flagged contracts have no numbered clauses at all (a joint filing agreement, a power of attorney, short letters), so a split by sentence is the right result for them.

## Risk knowledge base

`data/risk_kb.json` defines the risks every contract is checked for: the same 15 categories as `data/eval/labels.json`, so each can be scored against CUAD. Each entry has:

| Field | Used for |
|---|---|
| `search_queries` | Retrieving candidate clauses from the contract |
| `why_risky`, `balanced_version`, `red_flags` | The LLM prompt that judges a clause and suggests fairer wording |
| `clause_types` | Matching the chunker's clause labels |
| `cuad_category` | Linking to CUAD labels for evaluation |

`src/knowledge_base.py` validates the file with Pydantic (`load_kb()`), and `scripts/load_kb.py` embeds it into a `risk_kb` Chroma collection:

```
python scripts/load_kb.py
python scripts/load_kb.py --preview test_contract_contractscan.pdf
```

Categories: Cap On Liability, Uncapped Liability, Termination For Convenience, Non-Compete, IP Ownership Assignment, Anti-Assignment, Change Of Control, Exclusivity, Audit Rights, Insurance, Renewal Term, Liquidated Damages, No-Solicit Of Employees, Irrevocable Or Perpetual License, Governing Law.

The descriptions are general commercial-contract guidance for the app to reason with, not legal advice.

## Roadmap

- [x] Parsing, chunking, embedding, vector search
- [x] Test on CUAD (text and PDF); build a labelled test set
- [x] Risk knowledge base (15 CUAD categories)
- [ ] Per-category retrieval + cross-encoder reranking
- [ ] LLM analysis with JSON schema, Pydantic validation and quote checking
- [ ] Evaluation: retrieval hit rate, citation validity
- [ ] FastAPI + Docker + deployment
