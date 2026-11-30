import hashlib
import re
from html import escape
from pathlib import Path

import streamlit as st

from src.analyzer import NEUTRAL, analyse, cache_path, find_parties, load_cached, preamble_text, save_cached
from src.chunker import create_chunks
from src.embedder import Embedder
from src.knowledge_base import load_kb
from src.llm import GroqLLM, LLMError
from src.parser import parse_contract
from src.retriever import Reranker, Retriever, chunk_text
from src.vectordb import VectorDB

ROOT = Path(__file__).resolve().parent
SAMPLE_PDF = ROOT / "test_contract_contractscan.pdf"
CSS = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")

COLLECTION_NAME = "contracts"

RISK_LABELS = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}

EXAMPLE_QUESTIONS = [
    "How can the agreement be terminated?",
    "When are payments due?",
    "What happens to confidential information?",
    "Who owns the work produced?",
    "Which law governs the contract?",
]

# Reranker relevance (0-1) needed to show a search result as a match
STRONG_MATCH = 0.5
RELATED_MATCH = 0.1

# Words too common to highlight in search results
STOPWORDS = {"what", "when", "which", "who", "whom", "does", "will", "with", "from", "that", "this", "there", "their",
             "they", "have", "about", "into", "under", "agreement", "contract", "happens", "the", "and", "can", "are"}


# ---------------------------------------
# Models and per-contract work, cached
# ---------------------------------------

# Loaded once per server process instead of on every rerun
@st.cache_resource
def load_embedder():
    return Embedder()


@st.cache_resource
def load_vectordb():
    return VectorDB()


@st.cache_resource
def load_retriever():
    return Retriever(load_embedder(), load_vectordb(), reranker=Reranker())


@st.cache_resource
def load_llm():
    return GroqLLM()


@st.cache_data(show_spinner=False)
def read_contract(doc_id, pdf_bytes):
    """
    Parses, chunks and indexes a contract (indexing is skipped if already stored).
    """

    clauses = parse_contract(pdf_bytes)

    if clauses:
        chunks = create_chunks(clauses, doc_id, load_embedder())
        collection = load_vectordb().get_collection(COLLECTION_NAME)

        if not load_vectordb().has_document(collection, doc_id):
            load_vectordb().add_chunks(collection, chunks, load_embedder().embed_texts([c["embed_text"] for c in chunks]))

    return clauses


# One LLM request per contract, not one per rerun
@st.cache_data(show_spinner=False)
def load_parties(doc_id, preamble):
    return [(p.name, p.role) for p in find_parties(load_llm(), preamble)]


@st.cache_data(show_spinner=False)
def search(doc_id, query, top_k=3):
    """
    Dense search for candidates, then the cross-encoder reranks them.
    """

    collection = load_vectordb().get_collection(COLLECTION_NAME)
    candidates = load_vectordb().search(collection, load_embedder().embed_query(query), top_k=10, doc_id=doc_id)
    scores = load_retriever().reranker.score([(query, chunk_text(c)) for c in candidates])

    for candidate, score in zip(candidates, scores):
        candidate["relevance"] = score

    return sorted(candidates, key=lambda c: -c["relevance"])[:top_k]


# ---------------------------------------
# HTML pieces
# ---------------------------------------

def location(metadata):
    number = metadata["sub_clause_number"] or metadata["clause_number"] or "-"
    return f"Clause {escape(number)} · p. {metadata['page']}"


def risk_card(f):
    """
    One analysed risk as a collapsible card, closed so the list reads as an overview.
    """

    if f.quote:
        quote = f'<p class="cs-quote">“{escape(f.quote)}”</p>'
    else:
        quote = '<p class="cs-meta">The quote could not be matched to the clause, so it is not shown.</p>'

    rewrite = ""
    if f.suggested_rewrite:
        rewrite = f'<p class="cs-label">Fairer wording</p><p class="cs-rewrite">{escape(f.suggested_rewrite)}</p>'

    return f"""
<details class="cs-card {f.risk_level}">
  <summary>
    <span class="cs-pill">{RISK_LABELS[f.risk_level]}</span>
    <span class="cs-title">{escape(f.name)}</span>
    <span class="cs-where">Clause {escape(f.clause_number)} · p. {f.page}</span>
  </summary>
  <div class="cs-body">
    {quote}
    <p>{escape(f.explanation)}</p>
    <p class="cs-meta">Favours: {escape(f.favours)}</p>
    {rewrite}
    <details class="cs-clause">
      <summary>Full clause ({escape(f.heading)})</summary>
      <p>{escape(f.clause_text)}</p>
    </details>
  </div>
</details>"""


def location_card(result):
    """
    Where a found risk is, before (or without) the AI analysis.
    """

    clause = result.clauses[0]

    return f"""
<details class="cs-card">
  <summary>
    <span class="cs-title">{escape(result.name)}</span>
    <span class="cs-where">{location(clause['metadata'])}</span>
  </summary>
  <div class="cs-body">
    <p class="cs-label">{escape(clause['metadata']['heading'])}</p>
    <p>{escape(clause['text'])}</p>
  </div>
</details>"""


def absent_block(names):

    chips = "".join(f'<span class="cs-chip">{escape(n)}</span>' for n in names)

    return (
        '<div class="cs-absent"><p class="cs-label">Not found in this contract</p>'
        '<span class="cs-meta">A missing clause can be a risk too: no liability cap, for example, means liability is unlimited.</span>'
        f'<div class="cs-chips">{chips}</div></div>'
    )


def highlight(text, query):
    """
    Escapes the text and marks words from the query (and their endings).
    """

    words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", query)} - STOPWORDS
    text = escape(text)

    if not words:
        return text

    # Match on the stem so "terminated" also marks "termination"
    stems = sorted({w[:max(4, len(w) - 3)] for w in words}, key=len, reverse=True)
    pattern = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in stems) + r")\w*", re.IGNORECASE)

    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", text)


def search_card(result, query):

    strong = result["relevance"] >= STRONG_MATCH

    return f"""
<div class="cs-card match">
  <div class="cs-card-head">
    <span class="cs-pill{'' if strong else ' quiet'}">{'Strong match' if strong else 'Related'}</span>
    <span class="cs-title">{escape(result['metadata']['heading'])}</span>
    <span class="cs-where">{location(result['metadata'])}</span>
  </div>
  <div class="cs-body"><p>{highlight(result['text'], query)}</p></div>
</div>"""


# ---------------------------------------
# Page
# ---------------------------------------

st.set_page_config(page_title="ContractScan", page_icon="📄", layout="centered")
st.html(f"<style>{CSS}</style>")

st.html(
    '<div class="cs-brand"><div class="cs-logo"></div><div class="cs-name">ContractScan</div></div>'
    '<p class="cs-tagline">Find the clauses that put you at risk before you sign.</p>'
)

uploaded_file = st.file_uploader("Upload a contract (PDF)", type=["pdf"])

if uploaded_file is None and not st.session_state.get("use_sample"):
    if st.button("Try a sample contract"):
        st.session_state["use_sample"] = True
        st.rerun()

    st.html(
        '<div class="cs-features">'
        '<div class="cs-feature"><b>15 risk checks</b><span>Liability caps, IP ownership, non-competes, '
        'auto-renewal and more, matched to the exact clause.</span></div>'
        '<div class="cs-feature"><b>Judged for your side</b><span>Pick the party you represent and every '
        'risk is rated high, medium or low for you.</span></div>'
        '<div class="cs-feature"><b>Every quote checked</b><span>Quotes are verified against the contract '
        'text, and each risk comes with fairer wording.</span></div>'
        "</div>"
    )
    st.html('<p class="cs-footer">ContractScan highlights risks to discuss; it is not legal advice.</p>')
    st.stop()

if uploaded_file is not None:
    st.session_state["use_sample"] = False
    pdf_bytes, file_name = uploaded_file.getvalue(), uploaded_file.name
else:
    pdf_bytes, file_name = SAMPLE_PDF.read_bytes(), "Sample services agreement"

# Same file -> same doc_id, so chunk IDs never collide across contracts
doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]

with st.spinner("Reading the contract..."):
    clauses = read_contract(doc_id, pdf_bytes)

if not clauses:
    st.error("No text found in this PDF. Scanned PDFs are not supported yet.")
    st.stop()

collection = load_vectordb().get_collection(COLLECTION_NAME)

# Every click reruns this script, so the scan is kept per contract for the session
scan_key = f"scan_{doc_id}"

if scan_key not in st.session_state:
    with st.spinner("Checking 15 risk categories..."):
        st.session_state[scan_key] = load_retriever().scan(load_kb(), collection, doc_id)

risk_results = st.session_state[scan_key]
found = sorted((r for r in risk_results if r.present), key=lambda r: -r.top_score)
not_found = [r.name for r in risk_results if not r.present]

# The AI step needs GROQ_API_KEY; without it the app still shows where each risk is
try:
    llm = load_llm()
except LLMError:
    llm = None

parties = []
if llm:
    with st.spinner("Finding the parties..."):
        parties = load_parties(doc_id, preamble_text(clauses))

pages = max(c["page"] for c in clauses)
party_names = " · ".join(escape(name) for name, _ in parties) or "Not identified"

st.html(
    '<div class="cs-overview">'
    f"<div><small>Contract</small><span>{escape(file_name)}</span></div>"
    f"<div><small>Pages</small><span>{pages}</span></div>"
    f"<div><small>Parties</small><span>{party_names}</span></div>"
    "</div>"
)

risk_tab, search_tab = st.tabs(["Risk review", "Search the contract"])

with risk_tab:

    findings = None

    if llm is None:
        st.info("AI analysis is off (no GROQ_API_KEY), so risks are listed without a rating.")

    elif found:
        options = [f"{role} ({name})" for name, role in parties] + ["Neutral"]
        choice = st.segmented_control("Review the contract as", options, default=options[0])

        # Deselecting the active option returns None; treat it as the default
        index = options.index(choice) if choice else 0
        party = parties[index][1] if index < len(parties) else NEUTRAL

        path = cache_path(doc_id, party, llm.model)
        findings = load_cached(path)

        if findings is None:
            button_slot = st.empty()

            if button_slot.button("Analyse risks", type="primary"):
                button_slot.empty()

                with st.spinner("Reviewing each risk..."):
                    findings = analyse(llm, risk_results, load_kb(), party)
                save_cached(path, findings)

    if findings is None:
        st.subheader(f"{len(found)} risk{'s' if len(found) != 1 else ''} found", anchor=False)

        if llm and found:
            st.caption("Press Analyse risks to see how serious each one is for your side, with fairer wording.")

        st.html("".join(location_card(r) for r in found))
    else:
        # not_applicable: the retriever matched a clause the AI says is about something else
        applicable = [f for f in findings if f.risk_level != "not_applicable"]
        not_found += [f.name for f in findings if f.risk_level == "not_applicable"]

        st.subheader(f"{len(applicable)} risk{'s' if len(applicable) != 1 else ''} found", anchor=False)
        st.html("".join(risk_card(f) for f in applicable))

    if not_found:
        st.html(absent_block(not_found))

with search_tab:

    st.caption("Ask a question in plain English and get the clauses that answer it.")

    picked = st.pills("Try", EXAMPLE_QUESTIONS, key="example_question", label_visibility="collapsed")
    query = st.text_input(
        "Search the contract",
        value=picked or "",
        placeholder="e.g. Can the supplier subcontract the work?",
        label_visibility="collapsed",
    )

    if query.strip():
        with st.spinner("Searching..."):
            results = search(doc_id, query.strip())

        matches = [r for r in results if r["relevance"] >= RELATED_MATCH]

        if matches:
            st.html("".join(search_card(r, query) for r in matches))
        else:
            st.info("No clause clearly answers that. Try different words, or a narrower question.")

st.html('<p class="cs-footer">ContractScan highlights risks to discuss; it is not legal advice.</p>')
