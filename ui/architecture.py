"""
The "Architecture" view of the Streamlit app: how DocuMind is built in THIS section.

Each branch has its own version of this file: the diagrams highlight (in gold) what the
section changed, and "What's different" explains the change from the previous branch.
The LangGraph diagram is drawn from the running graph itself, so it always matches the code.
"""

import streamlit as st

from app.config import Settings
from app.generation.prompts import load_prompt

GOLD, PANEL, EDGE, TEXT, MUTED = "#D4A537", "#2A2B30", "#4A4B52", "#E6E4E0", "#9E9B95"

# ---------------------------------------------------------------
# What this section is (edit these per branch)
# ---------------------------------------------------------------
SECTION = "Section 6 · API"
BRANCH = "06-api"
PREVIOUS = "05-generation"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .txt .pdf .docx .html .csv\nfolder, or POST /documents", True),
    ("Loaders", "LOADERS registry\n+ clean text", False),
    ("Chunker", "fixed · recursive\n· markdown", False),
    ("Context", "optional: title › section\nor an LLM sentence", False),
    ("Embeddings", "providers/\nembeddings.py", False),
    ("Vector store", "Chroma or Qdrant\nUUID ids", False),
]
QUERY = [
    ("Question", "UI · CLI · POST /chat\n+ history", True),
    ("Transform", "rewrite · multi-query\n· HyDE · decompose", False),
    ("Retrieve", "vectors + BM25\n→ RRF · fetch_k", False),
    ("Rerank", "LLM or cross-encoder\n→ top_k (+ parents)", False),
    ("Generator", "versioned prompt file\n→ RagAnswer (JSON)", False),
    ("Answer", "streamed · quotes checked\n· or \"I don't know\"", False),
]
GOLD_NODES: set[str] = set()  # LangGraph nodes new or changed here (none: same graph)

# Section 6: the layers a request goes through (all new here)
API_LAYERS = [
    ("Client", "curl · scripts/api_client.py\n· the UI (Section 7)", True),
    ("Middleware", "X-Request-ID · timing log\n· errors → one JSON shape", True),
    ("Routes", "/chat · /chat/stream (SSE)\n/documents · /jobs · /health", True),
    ("Services", "ChatService\nDocumentService", True),
    ("Graph + providers", "Sections 1-5, unchanged\nOpenAI · vector store", False),
]

MODULES = [
    ("Settings", "app/config.py", "Every setting, read from .env"),
    ("Providers", "app/providers/", "One factory per service: LLM, embeddings, vector store"),
    ("Vector DBs", "app/providers/vectorstore.py", "Chroma or Qdrant (+ read chunks back, count)"),
    ("Ingestion", "app/ingestion/", "Load → chunk → (context) → store with stable ids"),
    ("Context", "app/ingestion/contextual.py", "Contextual chunks: headers or an LLM sentence"),
    ("Transforms", "app/retrieval/query_transform.py", "Rewrite, multi-query, HyDE, decompose"),
    ("Hybrid", "app/retrieval/hybrid.py", "BM25 + vector search, merged with RRF"),
    ("Corpus", "app/retrieval/corpus.py", "Cached copy of all chunks, for BM25 and parents"),
    ("Reranker", "app/retrieval/reranker.py", "RERANKERS: llm · cross-encoder · none"),
    ("Parents", "app/retrieval/parents.py", "Swap each hit for its whole section"),
    ("Filters", "app/retrieval/filters.py", "One filter dict, translated for each database"),
    ("Prompt files", "prompts/*.yaml", "Every prompt, one file per version (rag_answer v1, v2)"),
    ("Prompt loader", "app/generation/prompts.py", "Reads the YAML files into prompt templates"),
    ("Generator", "app/generation/generator.py", "Router, chat reply, and the RagAnswer schema"),
    ("Citations", "app/generation/citations.py", "Is each quote really in the passage it cites?"),
    ("Streaming", "app/generation/streaming.py", "Steps + the answer as it is written (CLI, UI)"),
    ("Graph", "app/graph/", "generate: weak context → \"I don't know\" with no LLM call"),
    ("API app", "app/api/main.py", "create_app(): startup, middleware, routes"),
    ("API routes", "app/api/routes/", "chat (JSON + SSE), documents + jobs, health"),
    ("API schemas", "app/api/schemas.py", "Every request and response body, validated"),
    ("API services", "app/api/services.py", "The work behind the routes: no HTTP inside"),
    ("API wiring", "app/api/deps.py", "Hands each route its service · X-API-Key check"),
    ("API errors", "app/api/errors.py", "Every failure → {error: {code, message, request_id}}"),
    ("Interfaces", "app/cli.py · ui/", "CLI (ask, serve) and this app: same graph"),
    ("API client", "scripts/api_client.py", "Streams an answer over HTTP; uploads and polls"),
    ("Experiments", "scripts/compare_*.py", "Retrieval hit rate; prompt versions side by side"),
]

WHATS_DIFFERENT = """
**Sections 1-5 built the chatbot; Section 6 lets any program use it, over HTTP.**
The graph is unchanged. A FastAPI app (`app/api/`) wraps it.

- **Endpoints:** `POST /chat` (the whole answer as JSON), `POST /chat/stream` (the answer
  as it is written, as Server-Sent Events), `POST /documents` (upload), `GET /jobs/{id}`,
  `GET /documents`, `GET /health` and `GET /health/ready`.
- **Stream or poll:** an answer takes seconds, so it streams. Ingesting takes minutes, so
  upload answers at once with `202 Accepted` and a job id, and the client polls the job.
- **Layers:** routes handle HTTP, services do the work, providers talk to OpenAI and the
  database. Routes are *handed* their service (dependency injection), so the tests run the
  whole API with a fake LLM.
- **One contract:** `schemas.py` validates every request (bad ones get `422`) and shapes
  every response. Every error has the same JSON shape, with a request id.
- **Safe defaults:** upload size and type limits, file names that can't escape the upload
  folder, an optional `API_KEY`, and no internal details in error messages.
- **Try it:** `uv run python -m app.cli serve`, then open http://localhost:8000/docs.
  This app still calls the graph directly: Section 7 moves it onto the API.
"""


# ---------------------------------------------------------------
# Drawing helpers (Graphviz DOT, rendered by st.graphviz_chart)
# ---------------------------------------------------------------
def node(name: str, label: str, sub: str, highlight: bool) -> str:
    fill, border, color = ("#3A3220", GOLD, GOLD) if highlight else (PANEL, EDGE, TEXT)
    sub = sub.replace("\n", "<BR/>")  # "\n" in a subtitle = a second line
    html = (f'<<B>{label}</B><BR/><FONT POINT-SIZE="10" COLOR="{MUTED}">{sub}</FONT>>')
    return (f'{name} [label={html}, shape=box, style="rounded,filled", fillcolor="{fill}", '
            f'color="{border}", fontcolor="{color}", fontname="Helvetica", margin="0.2,0.1"];')


def pipeline_dot(steps: list[tuple[str, str, bool]], title: str) -> str:
    names = [f"n{i}" for i in range(len(steps))]
    lines = [f'digraph {{ rankdir=LR; bgcolor="transparent"; label="{title}"; labelloc=t; '
             f'fontcolor="{MUTED}"; fontname="Helvetica"; fontsize=12;',
             f'edge [color="{MUTED}", arrowsize=0.7];']
    lines += [node(n, *step) for n, step in zip(names, steps, strict=True)]
    lines += [" -> ".join(names) + ";", "}"]
    return "\n".join(lines)


def langgraph_dot(graph) -> str:
    """Draw the compiled LangGraph graph: solid = always, dashed = chosen by the router."""
    g = graph.get_graph()
    lines = ['digraph { rankdir=LR; bgcolor="transparent";',
             f'node [fontname="Helvetica", fontcolor="{TEXT}"];',
             f'edge [color="{MUTED}", arrowsize=0.7];']
    for name in g.nodes:
        if name in ("__start__", "__end__"):
            label = "START" if name == "__start__" else "END"
            lines.append(f'"{name}" [label="{label}", shape=circle, style=filled, '
                         f'fillcolor="{PANEL}", color="{EDGE}", fontsize=10];')
        else:
            gold = name in GOLD_NODES
            lines.append(f'"{name}" [shape=box, style="rounded,filled", '
                         f'fillcolor="{"#3A3220" if gold else PANEL}", '
                         f'color="{GOLD if gold else EDGE}"];')
    for edge in g.edges:
        style = 'style=dashed, color="#D4A537"' if edge.conditional else ""
        lines.append(f'"{edge.source}" -> "{edge.target}" [{style}];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------
# The view
# ---------------------------------------------------------------
def render(settings: Settings, graph) -> None:
    st.markdown(f"### 🏗️ How DocuMind is built: {SECTION}")
    st.caption(f"Branch `{BRANCH}` · gold = built or changed in this section")

    st.markdown("#### What's different from the previous branch")
    with st.container(border=True):
        st.markdown(WHATS_DIFFERENT)
        if PREVIOUS:
            st.code(f"git diff {PREVIOUS} {BRANCH} --stat", language="bash")

    st.markdown("#### The two flows")
    st.graphviz_chart(pipeline_dot(INGESTION, "INGESTION · once per document"), width="stretch")
    st.graphviz_chart(pipeline_dot(QUERY, "QUESTION · every message"), width="stretch")

    st.markdown("#### The API: the layers a request goes through")
    st.graphviz_chart(pipeline_dot(API_LAYERS, "HTTP REQUEST · uv run python -m app.cli serve"),
                      width="stretch")
    st.caption("Each layer only talks to the one beside it. Routes never build an LLM or open "
               "a database: they are handed a service, and the service is handed its providers.")

    st.markdown("#### The LangGraph flow (drawn from the running app)")
    st.graphviz_chart(langgraph_dot(graph), width="stretch")
    st.caption("Dashed gold arrows: the router chooses one. Small talk and general questions → "
               "`chat`; company questions → `transform → retrieve → rerank → generate`. "
               "Both reply nodes stream their tokens.")

    prompt = load_prompt("rag_answer", settings.rag_prompt_version)
    st.markdown("#### The answer prompt in use")
    st.caption(f"`prompts/{prompt.path.name}` · {prompt.description}")
    with st.expander("Show the prompt: system message, then the conversation, then human"):
        st.code(prompt.system, language="markdown")
        st.code(prompt.human, language="markdown")

    st.markdown("#### Running with")
    items = config_items(settings)
    for start in range(0, len(items), 4):  # rows of 4 cards
        for col, (label, value) in zip(st.columns(4), items[start:start + 4], strict=False):
            with col.container(border=True):
                st.caption(label)
                st.markdown(f"`{value}`")

    st.markdown("#### Where each part lives")
    st.table([{"Part": p, "Code": c, "Job": j} for p, c, j in MODULES], hide_index=True)


def config_items(settings: Settings) -> list[tuple[str, str]]:
    prompt = load_prompt("rag_answer", settings.rag_prompt_version)
    return [
        ("LLM", settings.llm_model),
        ("Embeddings", settings.embedding_model),
        ("Vector DB", settings.vector_store),
        ("Chunking · context", f"{settings.chunk_strategy} · {settings.contextual_chunks}"),
        ("Search", settings.retrieval_mode),
        ("Reranker", settings.reranker),
        ("Query transform", settings.query_transform),
        ("Candidates → top-k", f"{settings.fetch_k} → {settings.top_k}"),
        ("Parent context", "on" if settings.parent_context else "off"),
        ("Answer prompt", f"rag_answer {prompt.version}"),
        ("Answer format", "RagAnswer JSON · streamed"),
        ("\"I don't know\" below",
         f"relevance {settings.min_relevance:g}" if settings.reranker == "llm" else "LLM decides"),
        ("API key", "required" if settings.api_key else "off (local use)"),
        ("Upload limit", f"{settings.max_upload_mb} MB"),
        ("Upload folder", settings.upload_dir),
    ]
