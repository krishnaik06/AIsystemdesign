"""
DocuMind: Enterprise AI Knowledge Assistant (chat UI).

Run:  uv run streamlit run ui/streamlit_app.py

The UI is deliberately THIN: it only collects input and shows output.
All the real work happens in app/ (the same code the CLI uses).
Colours come from .streamlit/config.toml; the few extra styles are in CSS below.
"""

import base64
import html
import sys
import time
import typing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "app" importable when Streamlit runs this file

import streamlit as st  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.generation.prompts import load_prompt, versions  # noqa: E402
from app.generation.streaming import stream_graph  # noqa: E402
from app.graph.builder import graph_from_store  # noqa: E402
from app.ingestion.loaders import SUPPORTED  # noqa: E402
from app.ingestion.metadata import source_label  # noqa: E402
from app.ingestion.pipeline import ingest  # noqa: E402
from app.providers.embeddings import get_embeddings  # noqa: E402
from app.providers.llm import get_llm  # noqa: E402
from app.providers.vectorstore import (  # noqa: E402
    clear_vector_store,
    get_vector_store,
    stored_metadatas,
)
from ui.architecture import render as render_architecture  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample"
UPLOAD_DIR = ROOT / "storage" / "uploads"
LOGO = ROOT / "ui" / "assets" / "logo.png"
GOLD = "#D4A537"

st.set_page_config(page_title="DocuMind · Knowledge Assistant", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")  # top of the sidebar
LOGO_B64 = base64.b64encode(LOGO.read_bytes()).decode()  # for the logo next to the title
settings = get_settings()

st.markdown(
    f"""
<style>
  .app-header   {{ display: flex; align-items: center; gap: 1rem; }}
  .app-logo     {{ height: 3.6rem; }}
  .app-title    {{ color: {GOLD}; font-size: 1.6rem; font-weight: 700; margin: 0; }}
  .app-subtitle {{ color: #B9B6B0; margin: .25rem 0 0 0; }}
  .user-bubble  {{ background: #33343A; border-radius: 10px; padding: .6rem .9rem;
                   display: inline-block; }}
  .meta         {{ color: #9E9B95; font-size: .9rem; margin-top: .4rem; }}
  .kb-file      {{ font-size: .9rem; margin: .15rem 0; }}
  .quote        {{ color: #B9B6B0; font-size: .9rem; margin: 0 0 .35rem 1.6rem; }}
</style>
""",
    unsafe_allow_html=True,
)

USER_AVATAR = ":material/person:"
# What the app does next, once a step has finished (shown while the answer streams).
NEXT_STEP = {"transform": "🔎 Searching the documents…", "retrieve": "⚖️ Ranking the passages…",
             "rerank": "✍️ Writing the answer…"}


def next_step(node: str, update: dict) -> str:
    if node == "route":
        return "💬 Replying…" if update.get("route") == "chat" else "🔎 Searching the documents…"
    return NEXT_STEP.get(node, "")
BOT_AVATAR = ":material/smart_toy:"


# ---------------------------------------------------------------
# Build the components ONCE and reuse them across reruns
# (Streamlit re-runs this whole script on every click).
# ---------------------------------------------------------------
@st.cache_resource
def get_store():
    return get_vector_store(settings, get_embeddings(settings))


@st.cache_resource
def get_graph(retrieval_mode: str, reranker: str, query_transform: str, parent_context: bool,
              rag_prompt_version: str):
    """One graph per combination of the options picked in the sidebar."""
    chosen = settings.model_copy(update={
        "retrieval_mode": retrieval_mode, "reranker": reranker,
        "query_transform": query_transform, "parent_context": parent_context,
        "rag_prompt_version": rag_prompt_version,
    })
    return graph_from_store(get_store(), get_llm(chosen), chosen)


def options(field: str) -> list[str]:
    """The allowed values of a Literal setting, e.g. ["vector", "hybrid"]."""
    return list(typing.get_args(Settings.model_fields[field].annotation))


def knowledge_base(vector_store) -> tuple[int, list[str]]:
    """(number of chunks, sorted list of file names) currently in the vector store."""
    metadatas = stored_metadatas(vector_store)
    return len(metadatas), sorted({m.get("source", "unknown") for m in metadatas})


def to_history(messages: list[dict]) -> list:
    """Turn the chat shown on screen into LangChain messages for the LLM."""
    return [
        HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
        for m in messages
    ]


def source_line(i: int, doc) -> str:
    score = doc.metadata.get("rerank_score")  # set by the reranker (Section 4)
    relevance = f" · relevance {score:g}" if score is not None else ""
    return f"[{i}] {source_label(doc.metadata)}{relevance}"


def show_user(content: str) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        # escape: the user's text is shown as text, never as HTML
        bubble = f'<div class="user-bubble">{html.escape(content)}</div>'
        st.markdown(bubble, unsafe_allow_html=True)


CHECK = {True: "✓ quote found in the passage", False: "⚠️ quote NOT found in the passage",
         None: ""}


def show_citations(citations: list[dict]) -> None:
    """Section 5: each cited passage, its quote, and whether the quote is really in it."""
    for c in citations:
        st.markdown(f"[{c['passage']}] {c['source']} · {CHECK[c['verified']]}")
        if c["quote"]:
            quote = html.escape(c["quote"])  # model output: shown as text, never as HTML
            st.markdown(f'<div class="quote">“{quote}”</div>', unsafe_allow_html=True)


def assistant_body(message: dict) -> None:
    """Everything inside an assistant message: answer, timing, citations, passages."""
    documents = message.get("documents")
    if message.get("answerable") is False:
        st.caption("⚠️ Not found in the documents")
    st.markdown(message["content"])
    if message.get("seconds") is not None:
        st.markdown(f'<div class="meta">Response time: {message["seconds"]:.2f} seconds'
                    '</div>', unsafe_allow_html=True)
    if message.get("queries"):  # the query transform changed what was searched for
        st.caption("🔎 Searched for: " + " · ".join(f"“{q[:120]}”" for q in message["queries"]))
    if message.get("citations"):
        with st.container(border=True):
            st.markdown("**Cited Sources**")
            show_citations(message["citations"])
    if documents:  # chat and general answers have no sources
        label = (f"All {len(documents)} retrieved passages"
                 if message.get("answerable", True) else "What was searched")
        with st.expander(label):
            for i, doc in enumerate(documents, 1):
                st.caption(f"{source_line(i, doc)}\n\n{doc.page_content[:500]}")


def show_assistant(message: dict) -> None:
    # One container inside the message box, like the streaming message below: the same
    # layout in every run, so Streamlit never shows leftovers of the previous run.
    with st.chat_message("assistant", avatar=BOT_AVATAR), st.container():
        assistant_body(message)


# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.markdown(
    f'<div class="app-header"><img class="app-logo" src="data:image/png;base64,{LOGO_B64}" '
    'alt="KN logo"><div><div class="app-title">Enterprise AI Knowledge Assistant</div>'
    '<div class="app-subtitle">DocuMind v0.2 · Section 5 — Generation</div></div></div>',
    unsafe_allow_html=True,
)
st.divider()

# No API key → explain how to fix it, and stop.
key = settings.openai_api_key
if key is None or not key.get_secret_value().strip():
    st.error(
        "**OPENAI_API_KEY is not set.**\n\n"
        "1. `cp .env.example .env`\n"
        "2. Paste your key after `OPENAI_API_KEY=` in `.env`\n"
        "3. Restart: `uv run streamlit run ui/streamlit_app.py`"
    )
    st.stop()

vector_store = get_store()

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "seconds", "documents"}]

# ---------------------------------------------------------------
# Sidebar: knowledge base
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### Knowledge Base")
    uploads = st.file_uploader(
        "Upload documents",
        type=sorted(s.lstrip(".") for s in SUPPORTED),
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if st.button("Process Documents", type="primary", width="stretch"):
        with st.spinner("Loading, chunking and embedding…"):
            if uploads:
                UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
                for upload in uploads:
                    path = UPLOAD_DIR / Path(upload.name).name  # keep only the file name
                    path.write_bytes(upload.getvalue())
                    ingest(path, vector_store, settings)
            else:  # nothing uploaded → load the sample documents
                ingest(SAMPLE_DIR, vector_store, settings)
        st.session_state.processed = True
        st.rerun()

    if not uploads:
        st.caption("No files selected? **Process Documents** loads the sample documents.")
    if st.session_state.pop("processed", False):
        st.success("✓ Documents processed")

    chunks, files = knowledge_base(vector_store)
    for name in files:
        st.markdown(f'<div class="kb-file">📄 {html.escape(name)}</div>', unsafe_allow_html=True)
    st.metric("Document chunks", chunks)

    # Metadata filter: search only the chosen files (none chosen = search everything)
    search_in = st.multiselect("Search only in", files, placeholder="All documents")

    if st.button("Clear Conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    with st.expander("Settings"):
        st.caption(f"Model: `{settings.llm_model}`  \nEmbeddings: `{settings.embedding_model}`")
        server = settings.qdrant_url if settings.vector_store == "qdrant" else None
        where = server or "local folder"
        st.caption(f"Vector DB: `{settings.vector_store}` ({where}) · "
                   f"collection `{settings.collection_name}`")
        st.caption(
            f"Chunking: `{settings.chunk_strategy}` · size {settings.chunk_size}"
            f" · overlap {settings.chunk_overlap} · top-k {settings.top_k}"
        )
        if st.button("🗑️ Clear knowledge base", width="stretch"):
            clear_vector_store(vector_store)
            st.rerun()

        # Section 4: switch retrieval techniques live, to compare their answers.
        st.markdown("**Retrieval**")
        retrieval = {
            "retrieval_mode": st.selectbox(
                "Search", options("retrieval_mode"),
                index=options("retrieval_mode").index(settings.retrieval_mode),
                help="hybrid = vector search + BM25 keyword search, merged with RRF"),
            "reranker": st.selectbox(
                "Reranker", options("reranker"), index=options("reranker").index(settings.reranker),
                help=f"Fetch {settings.fetch_k} candidates, keep the best {settings.top_k}"),
            "query_transform": st.selectbox(
                "Query transform", options("query_transform"),
                index=options("query_transform").index(settings.query_transform)),
            "parent_context": st.toggle(
                "Send whole sections", value=settings.parent_context,
                help="Parent-document retrieval: the LLM sees the section around each hit"),
        }

        # Section 5: which version of prompts/rag_answer.*.yaml writes the answers.
        st.markdown("**Generation**")
        prompt_choices = ["latest", *versions("rag_answer")]
        retrieval["rag_prompt_version"] = st.selectbox(
            "Answer prompt", prompt_choices,
            index=prompt_choices.index(settings.rag_prompt_version)
            if settings.rag_prompt_version in prompt_choices else 0,
            help="The files in prompts/: compare how each version answers")
        st.caption(load_prompt("rag_answer", retrieval["rag_prompt_version"]).description)

try:
    graph = get_graph(**retrieval)
except RuntimeError as error:  # e.g. the cross-encoder extra is not installed
    st.error(str(error))
    st.stop()
settings = settings.model_copy(update=retrieval)  # what's in use now (Architecture view)

# ---------------------------------------------------------------
# Chat, or the Architecture view
# ---------------------------------------------------------------
view = st.radio("View", ["💬 Chat", "🏗️ Architecture"], horizontal=True,
                label_visibility="collapsed")
if view == "🏗️ Architecture":
    render_architecture(settings, graph)  # how the app is built (ui/architecture.py)
    st.stop()  # don't show the chat below

for message in st.session_state.messages:
    if message["role"] == "user":
        show_user(message["content"])
    else:
        show_assistant(message)

if chunks == 0 and not st.session_state.messages:
    st.info(
        "No documents processed yet. You can still chat and ask general questions, "
        "but to ask about your documents "
        "click **Process Documents** in the sidebar."
    )

if question := st.chat_input("Ask anything, or ask about your documents..."):
    history = to_history(st.session_state.messages)  # the conversation BEFORE this message
    st.session_state.messages.append({"role": "user", "content": question})
    show_user(question)

    # START → route → chat  OR  START → route → transform → retrieve → rerank → generate
    state = {"question": question, "history": history}
    if search_in:
        state["filters"] = {"source": search_in}  # only chunks from these files

    # Stream: show each step, then the answer as it is written (app/generation/streaming.py).
    start = time.perf_counter()
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        live = st.empty()  # the streaming view; the finished message replaces it
        with live.container():
            step, text = st.empty(), st.empty()
            step.caption("Thinking…")
            for event in stream_graph(graph, state):
                if event.kind == "step":
                    step.caption(next_step(event.node, event.data))
                elif event.kind == "text":
                    text.markdown(event.data + " ▌")
                else:
                    result = event.data
        seconds = time.perf_counter() - start

        reply = {
            "role": "assistant",
            "content": result["answer"],
            "seconds": seconds,
            "documents": result.get("documents"),
            # Show the search queries only when the transform changed them.
            "queries": ([] if result.get("queries", [question]) == [question]
                        else result["queries"]),
            "citations": result.get("citations", []),
            "answerable": result.get("answerable"),
        }
        st.session_state.messages.append(reply)
        with live.container():  # the same place, so the layout matches the next run
            assistant_body(reply)
