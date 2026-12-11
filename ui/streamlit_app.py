"""
DocuMind chat UI.

Run:  uv run streamlit run ui/streamlit_app.py

The UI is deliberately THIN: it only collects input and shows output.
All the real work happens in app/ (the same code the CLI uses).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "app" importable when Streamlit runs this file

import streamlit as st  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.graph.builder import build_rag_graph  # noqa: E402
from app.ingestion.loaders import SUPPORTED  # noqa: E402
from app.ingestion.pipeline import ingest  # noqa: E402
from app.providers.embeddings import get_embeddings  # noqa: E402
from app.providers.llm import get_llm  # noqa: E402
from app.providers.vectorstore import get_vector_store  # noqa: E402
from app.retrieval.retriever import get_retriever  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample"
UPLOAD_DIR = ROOT / "storage" / "uploads"

st.set_page_config(page_title="DocuMind", page_icon="📚")
settings = get_settings()


# ---------------------------------------------------------------
# Build the components ONCE and reuse them across reruns
# (Streamlit re-runs this whole script on every click).
# ---------------------------------------------------------------
@st.cache_resource
def get_components():
    vector_store = get_vector_store(settings, get_embeddings(settings))
    graph = build_rag_graph(get_llm(settings), get_retriever(vector_store, settings.top_k))
    return vector_store, graph


def chunk_count(vector_store) -> int:
    return len(vector_store.get(include=[])["ids"])


def show_sources(documents) -> None:
    with st.expander(f"📚 Sources ({len(documents)})"):
        for i, doc in enumerate(documents, start=1):
            page = doc.metadata.get("page")
            where = f", page {page + 1}" if isinstance(page, int) else ""
            st.markdown(f"**[{i}] {doc.metadata.get('source', 'unknown')}{where}**")
            st.caption(doc.page_content[:400] + ("…" if len(doc.page_content) > 400 else ""))


# ---------------------------------------------------------------
# No API key → explain how to fix it, and stop.
# ---------------------------------------------------------------
st.title("📚 DocuMind")
st.caption("Ask questions about your documents. Answers cite their sources.")

key = settings.openai_api_key
if key is None or not key.get_secret_value().strip():
    st.error(
        "**OPENAI_API_KEY is not set.**\n\n"
        "1. `cp .env.example .env`\n"
        "2. Paste your key after `OPENAI_API_KEY=` in `.env`\n"
        "3. Restart: `uv run streamlit run ui/streamlit_app.py`"
    )
    st.stop()

vector_store, graph = get_components()

# ---------------------------------------------------------------
# Sidebar: documents
# ---------------------------------------------------------------
with st.sidebar:
    st.header("📄 Documents")
    st.metric("Chunks in the vector store", chunk_count(vector_store))

    if st.button("Load sample documents", width="stretch"):
        with st.spinner("Loading, chunking and embedding…"):
            count = ingest(SAMPLE_DIR, vector_store, settings)
        st.success(f"Stored {count} chunks")
        st.rerun()

    uploads = st.file_uploader(
        "Add your own files", type=[s.lstrip(".") for s in SUPPORTED], accept_multiple_files=True
    )
    if uploads and st.button("Ingest uploaded files", width="stretch"):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        with st.spinner("Loading, chunking and embedding…"):
            total = 0
            for upload in uploads:
                path = UPLOAD_DIR / Path(upload.name).name  # keep only the file name
                path.write_bytes(upload.getvalue())
                total += ingest(path, vector_store, settings)
        st.success(f"Stored {total} chunks from {len(uploads)} file(s)")
        st.rerun()

    if st.button("🗑️ Clear the vector store", width="stretch"):
        vector_store.reset_collection()
        st.rerun()

    st.divider()
    st.caption(f"Model: `{settings.llm_model}` · Embeddings: `{settings.embedding_model}`")
    st.caption(
        f"Chunk size {settings.chunk_size} · overlap {settings.chunk_overlap}"
        f" · top-k {settings.top_k}"
    )
    if st.button("New chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------
# Chat
# ---------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "documents"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("documents"):
            show_sources(message["documents"])

if chunk_count(vector_store) == 0:
    st.info("The vector store is empty. Click **Load sample documents** in the sidebar to start.")

if question := st.chat_input("Ask about your documents…"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and thinking…"):
            result = graph.invoke({"question": question})  # START → retrieve → generate → END
        st.markdown(result["answer"])
        show_sources(result["documents"])

    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"], "documents": result["documents"]}
    )
