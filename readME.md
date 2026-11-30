# ContractScan

Upload a contract PDF, say which party you are, and ContractScan tells you which clauses are risky for you and why. It finds the clauses that fall under 15 common risk categories (liability caps, non-competes, IP assignment...), then an LLM rates each one high / medium / low for your side, quotes the exact words that matter (checked against the contract) and suggests fairer wording.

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

The AI analysis uses [Groq](https://console.groq.com) (free tier). Create an API key and put it in a `.env` file in the project root (git-ignored):

```
GROQ_API_KEY=your-key
```

Without a key the app still shows where each risk is, just without the analysis.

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

## Risk retrieval

`src/retriever.py` checks one contract against every category in the knowledge base:

1. **Dense search:** each of the category's `search_queries` is run against the contract's chunks, and the 20 best chunks (by their best score over the queries) become candidates.
2. **Rerank:** a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads each (query, chunk) pair together and rescores it from 0 to 1. This is more accurate than comparing two separate embeddings, but too slow to run over a whole contract, so it only sees the 20 candidates.
3. **Present or absent:** the category is flagged when the top score clears that category's threshold, and the best 2 clauses are kept as evidence.

The Streamlit app shows this as a "Risk scan" for every uploaded contract.

`scripts/eval_retrieval.py` measures it on the 102 CUAD test contracts, using CUAD's text because only the text has offsets that line up with the labelled spans. A chunk counts as correct if it overlaps a lawyer-labelled span. Contracts are split 50/50 by a hash of their title: thresholds are tuned on one half and reported on the other.

```
python scripts/eval_retrieval.py                 # full run (indexing is cached after the first run)
python scripts/eval_retrieval.py --from-results  # re-tune thresholds from the saved scores
```

Ranking, over the 479 (contract, category) pairs where the category is present:

| | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Dense search | 53.7% | 73.7% | 0.658 |
| Dense + rerank | **69.9%** | **85.8%** | **0.785** |

Present / absent detection on the held-out half (53 contracts × 15 categories):

| | Thresholds | Precision | Recall | F1 |
|---|---|---|---|---|
| Dense search | one global | 54.2% | 82.8% | 65.5% |
| Dense search | per category | 67.5% | 71.6% | 69.5% |
| Dense + rerank | one global | 68.9% | 53.4% | 60.2% |
| Dense + rerank | per category | 66.4% | 78.4% | **71.9%** |

What the numbers show:

- Reranking puts the right clause first in 16 more cases out of 100.
- With a single threshold, reranking makes detection *worse*. Cross-encoder scores cluster near 0 or 1, and how high a category scores depends on the category: contracts without an audit clause score below 0.01 for Audit Rights, while Exclusivity scores above 0.9 in many contracts that have no exclusivity clause. So every category gets its own threshold, saved in `data/eval/threshold.json`.
- Thresholds are tuned on Youden's J (true positive rate minus false positive rate), not F1. Many categories are present in most contracts (Governing Law in 83 of 102), so tuning on F1 rewards flagging everything; tuning on J doesn't.
- Weakest categories: Exclusivity (Hit@3 55%, F1 35%), Change Of Control and Uncapped Liability. Strongest: Governing Law, Anti-Assignment and Insurance (F1 86–94%).
- The per-category thresholds are tuned on about 49 contracts each, so treat them as rough; the test-half numbers above show how well they transfer.

## AI risk analysis

`src/analyzer.py` sends every risk the retriever found to an LLM (`openai/gpt-oss-120b` on Groq, via `src/llm.py`), judged for the party the user picks:

1. **Parties:** the model reads the preamble and lists the parties and their roles ("NovaTech Solutions Ltd, Supplier"). The user picks theirs, or "Neutral".
2. **Judgment:** one request per contract holds every found category, its knowledge base guidance (`why_risky`, `red_flags`, `balanced_version`) and its 1-2 clauses. For each category the model returns a risk level (high / medium / low / not_applicable), which party the clause favours, a quote, a short explanation and fairer wording.
3. **Structured output:** the reply must match a JSON schema generated from Pydantic models (Groq strict mode), and is validated again with Pydantic.
4. **Quote check:** every quote is checked against the clause text (ignoring case, curly quotes, odd spaces and hyphens; a quote shortened with "..." must have every piece in the clause, in order). Missing assessments and quotes that fail are asked again once; a quote that still fails is dropped and the finding marked unverified, so the app never shows contract text the contract doesn't contain.
5. **not_applicable** lets the model reject a clause the retriever matched by mistake; the app moves that category to "not found".

`src/llm.py` is the only Groq-specific code, so changing provider or model touches one file. Requests stay under the free tier's 8,000 tokens per minute (a long contract is split into several requests), the SDK waits and retries on rate limits, and results are cached in `data/cache/analysis/` per contract, party and model, so reopening a contract costs nothing.

```
python scripts/try_analysis.py test_contract_contractscan.pdf --party Client
```

On the test contract (which favours the Supplier), judged for the Client: liability cap, uncapped indemnity, IP ownership, one-way assignment and the perpetual licence over client data come out **high**; termination for convenience and governing law come out **low**. Judged for the Supplier, the same clauses come out low. Analysis takes 3-8 seconds.

Known limits: the quote check proves quotes are real, not that the explanation is right. In one early run the model wrote "the lesser of" where the clause says "the greater of". Measuring how often that happens is the next step.

## Roadmap

- [x] Parsing, chunking, embedding, vector search
- [x] Test on CUAD (text and PDF); build a labelled test set
- [x] Risk knowledge base (15 CUAD categories)
- [x] Per-category retrieval + cross-encoder reranking, evaluated on CUAD
- [x] LLM analysis (Groq) with JSON schema, Pydantic validation and quote checking
- [ ] Evaluation: does the LLM filter improve detection on CUAD, quote validity, explanation accuracy
- [ ] FastAPI + Docker + deployment
