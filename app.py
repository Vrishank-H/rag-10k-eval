"""Streamlit demo: pick a pipeline version, ask a question, see the
retrieved chunks and the generated answer side by side.

Run with: streamlit run app.py
"""
import streamlit as st

from src.config import PIPELINES
from src.eval import load_source_docs, build_chunks
from src.retrieve import Index
from src.generate import generate_answer

st.set_page_config(page_title="10-K RAG Assistant", layout="wide")
st.title("SEC 10-K RAG Assistant")
st.caption("Compares baseline dense retrieval against hybrid + reranked retrieval over the same filings.")

pipeline_name = st.selectbox("Pipeline", list(PIPELINES.keys()))
cfg = PIPELINES[pipeline_name]


@st.cache_resource
def get_index(name: str, chunking_strategy: str):
    docs = load_source_docs()
    chunks = build_chunks(docs, chunking_strategy)
    index = Index(collection_name=f"app-{name}")
    index.build(chunks)
    return index


docs_available = bool(load_source_docs())
if not docs_available:
    st.warning("No processed filings found. Run `python -m src.ingest` first.")
else:
    index = get_index(pipeline_name, cfg["chunking"])

    question = st.text_input("Ask a question about the filings")
    if question:
        with st.spinner("Retrieving..."):
            if cfg["retrieval"] == "dense":
                retrieved = index.dense_search(question, k=10)
            else:
                retrieved = index.hybrid_search(question, k=10)
            if cfg["rerank"]:
                retrieved = index.rerank(question, retrieved, k=5)
            else:
                retrieved = retrieved[:5]

        with st.spinner("Generating answer..."):
            answer = generate_answer(question, [text for _, text in retrieved])

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved chunks")
        for doc_id, text in retrieved:
            with st.expander(doc_id):
                st.write(text[:1500])
