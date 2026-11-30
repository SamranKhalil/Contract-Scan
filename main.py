import hashlib
from html import escape

import streamlit as st

from src.analyzer import NEUTRAL, analyse, cache_path, find_parties, load_cached, preamble_text, save_cached
from src.chunker import create_chunks
from src.embedder import Embedder
from src.knowledge_base import load_kb
from src.llm import GroqLLM, LLMError
from src.parser import parse_contract
from src.retriever import Reranker, Retriever
from src.vectordb import VectorDB

COLLECTION_NAME = "contracts"

RISK_LABELS = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}

# Cards for the analysed risks. Colours are translucent so they read on both
# Streamlit's light and dark themes; text inherits the theme's colour.
CARD_CSS = """
<style>
.risk-card {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-left: 4px solid var(--risk);
    border-radius: 8px;
    margin: 0 0 12px;
    background: rgba(128, 128, 128, 0.04);
}
.risk-card.high { --risk: #d92d20; --risk-soft: rgba(217, 45, 32, 0.12); }
.risk-card.medium { --risk: #b54708; --risk-soft: rgba(220, 104, 3, 0.14); }
.risk-card.low { --risk: #067647; --risk-soft: rgba(7, 148, 85, 0.12); }
.risk-card > summary {
    list-style: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 14px 16px;
}
.risk-card > summary::-webkit-details-marker { display: none; }
.risk-card > summary::after {
    content: "";
    margin-left: 4px;
    width: 8px;
    height: 8px;
    border-right: 2px solid currentColor;
    border-bottom: 2px solid currentColor;
    opacity: 0.5;
    transform: rotate(45deg);
    transition: transform 0.15s;
}
.risk-card[open] > summary::after { transform: rotate(225deg); }
.risk-level {
    flex: none;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: #fff;
    background: var(--risk);
    border-radius: 999px;
    padding: 3px 10px;
    min-width: 84px;
    text-align: center;
}
.risk-name { font-weight: 600; }
.risk-where { margin-left: auto; font-size: 0.85rem; opacity: 0.65; white-space: nowrap; }
.risk-body { padding: 0 16px 16px; line-height: 1.55; }
.risk-quote {
    margin: 0 0 12px;
    padding: 8px 12px;
    border-left: 3px solid var(--risk);
    background: var(--risk-soft);
    border-radius: 0 6px 6px 0;
    font-style: italic;
}
.risk-meta { font-size: 0.85rem; opacity: 0.65; margin: 8px 0 0; }
.risk-label { font-size: 0.8rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; opacity: 0.65; margin: 16px 0 4px; }
.risk-rewrite { padding: 10px 12px; border-radius: 6px; background: rgba(128, 128, 128, 0.08); }
.risk-clause { margin-top: 12px; font-size: 0.85rem; }
.risk-clause > summary { cursor: pointer; opacity: 0.65; }
.risk-clause p { opacity: 0.8; margin: 6px 0 0; }
@media (max-width: 640px) {
    .risk-card > summary { flex-wrap: wrap; }
    .risk-where { margin-left: 0; width: 100%; }
}
</style>
"""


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


# One LLM request per contract, not one per rerun
@st.cache_data(show_spinner=False)
def load_parties(doc_id, preamble):
    return [(p.name, p.role) for p in find_parties(load_llm(), preamble)]


def clause_location(clause):
    metadata = clause["metadata"]
    number = metadata["sub_clause_number"] or metadata["clause_number"] or "-"
    return f"clause {number} (p. {metadata['page']})"


def show_locations(found):
    """
    Where each found risk is, before (or without) the LLM analysis.
    """

    for result in found:
        # The best clause is the evidence; the runner-up only if it also clears the bar
        clauses = [c for c in result.clauses if c is result.clauses[0] or c["score"] >= result.top_score * 0.9]

        with st.expander(f"{result.name}: {', '.join(clause_location(c) for c in clauses)}"):
            for clause in clauses:
                st.markdown(f"**{clause['metadata']['heading']}** · {clause_location(clause)}")
                st.write(clause["text"])


def risk_card(f):
    """
    One analysed risk as a collapsible card, closed so the list reads as an overview.
    """

    if f.quote:
        quote = f'<p class="risk-quote">“{escape(f.quote)}”</p>'
    else:
        quote = '<p class="risk-meta">The quote could not be matched to the clause, so it is not shown.</p>'

    rewrite = ""
    if f.suggested_rewrite:
        rewrite = f'<p class="risk-label">Fairer wording</p><p class="risk-rewrite">{escape(f.suggested_rewrite)}</p>'

    return f"""
<details class="risk-card {f.risk_level}">
  <summary>
    <span class="risk-level">{RISK_LABELS[f.risk_level]}</span>
    <span class="risk-name">{escape(f.name)}</span>
    <span class="risk-where">Clause {escape(f.clause_number)} · p. {f.page}</span>
  </summary>
  <div class="risk-body">
    {quote}
    <p>{escape(f.explanation)}</p>
    <p class="risk-meta">Favours: {escape(f.favours)}</p>
    {rewrite}
    <details class="risk-clause">
      <summary>Full clause ({escape(f.heading)})</summary>
      <p>{escape(f.clause_text)}</p>
    </details>
  </div>
</details>"""


def show_findings(findings):

    st.html(CARD_CSS + "".join(risk_card(f) for f in findings))


st.title("Contract Scan PDF Parser")
uploaded_file = st.file_uploader("Upload pdf legal document", type=["pdf"])

if uploaded_file:
    # getvalue() rather than read(): read() returns b"" on a Streamlit rerun
    pdf_bytes = uploaded_file.getvalue()

    # Same file -> same doc_id, so chunk IDs never collide across contracts
    doc_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]

    embedder = load_embedder()
    vectordb = load_vectordb()
    collection = vectordb.get_collection(COLLECTION_NAME)

    # parsing the pdf
    clauses = parse_contract(pdf_bytes)

    if not clauses:
        st.error("No text found in this PDF. Scanned PDFs are not supported yet.")
        st.stop()

    # chunking the pdf
    chunks = create_chunks(clauses, doc_id, embedder)
    st.success(f"Extracted {len(clauses)} clauses and {len(chunks)} chunks")

    # adding chunks in the db for future referencing
    if vectordb.has_document(collection, doc_id):
        st.info("This contract is already indexed; skipping embedding.")
    else:
        with st.spinner("Embedding chunks..."):
            embeddings = embedder.embed_texts([chunk["embed_text"] for chunk in chunks])
            vectordb.add_chunks(collection, chunks, embeddings)

    # Check the contract against every risk category in the knowledge base
    st.header("Risk scan")

    # Every click reruns this script, so the scan is kept per contract for the session
    scan_key = f"scan_{doc_id}"

    if scan_key not in st.session_state:
        with st.spinner("Checking risk categories..."):
            st.session_state[scan_key] = load_retriever().scan(load_kb(), collection, doc_id)

    risk_results = st.session_state[scan_key]

    found = sorted((r for r in risk_results if r.present), key=lambda r: -r.top_score)
    not_found = [r.name for r in risk_results if not r.present]

    # The LLM step needs GROQ_API_KEY; without it the app still shows where each risk is
    try:
        llm = load_llm()
    except LLMError as error:
        llm = None
        st.info(f"AI analysis is off: {error}")

    findings = None

    if llm and found:
        with st.spinner("Finding the parties..."):
            parties = load_parties(doc_id, preamble_text(clauses))

        options = [f"{role} ({name})" for name, role in parties] + ["Neutral (rate how one-sided each clause is)"]
        choice = st.radio("Which party are you?", options, horizontal=True)
        party = parties[options.index(choice)][1] if options.index(choice) < len(parties) else NEUTRAL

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
        show_locations(found)
    else:
        # not_applicable: the retriever matched a clause the LLM says is about something else
        applicable = [f for f in findings if f.risk_level != "not_applicable"]
        not_found += [f.name for f in findings if f.risk_level == "not_applicable"]
        st.subheader(f"{len(applicable)} risk{'s' if len(applicable) != 1 else ''} found", anchor=False)
        show_findings(applicable)

    # A missing clause can itself be a risk (no liability cap means unlimited liability)
    if not_found:
        st.caption("Not found in this contract: " + ", ".join(not_found))

    # Query
    st.header("Search this contract")
    query = st.text_input("Query", value="supplier liability for indirect damages")

    if query:
        query_embedding = embedder.embed_query(query)
        results = vectordb.search(collection, query_embedding, top_k=3, doc_id=doc_id)

        for result in results:
            metadata = result["metadata"]
            clause = metadata["sub_clause_number"] or metadata["clause_number"]

            st.markdown(
                f"**{metadata['heading']}** · clause {clause or '-'} · "
                f"page {metadata['page']} · score {result['score']:.2f}"
            )
            st.write(result["text"])
            st.divider()

    with st.expander(f"All chunks ({len(chunks)})"):
        for chunk in chunks:
            st.subheader(f"{chunk['heading']}")

            st.write(f"**Chunk ID:** {chunk['chunk_id']}")
            st.write(f"**Clause Number:** {chunk['sub_clause_number'] or chunk['clause_number']}")
            st.write(f"**Clause Type:** {chunk['clause_type']}")
            st.write(f"**Page:** {chunk['page']}")
            st.write(f"**Tokens:** {chunk['tokens']}")

            st.write("**Text:**")
            st.write(chunk["text"])

            st.divider()
