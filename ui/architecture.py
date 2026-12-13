"""
The "Architecture" view of the Streamlit app: how DocuMind is built in THIS section.

Each branch has its own version of this file: the diagrams highlight (in gold) what the
section changed, and "What's different" explains the change from the previous branch.
The LangGraph diagram is drawn from the running graph itself, so it always matches the code.

Section 7: everything here comes from the API's GET /info (the `info` dict), not from app/.
The UI imports nothing from the server's code.
"""

import streamlit as st

GOLD, PANEL, EDGE, TEXT, MUTED = "#D4A537", "#2A2B30", "#4A4B52", "#E6E4E0", "#9E9B95"

# ---------------------------------------------------------------
# What this section is (edit these per branch)
# ---------------------------------------------------------------
SECTION = "Section 7 · Chat UI on the API"
BRANCH = "07-chat-ui"
PREVIOUS = "06-api"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .txt .pdf .docx .html .csv\nUI → POST /documents · CLI", True),
    ("Loaders", "LOADERS registry\n+ clean text", False),
    ("Chunker", "fixed · recursive\n· markdown", False),
    ("Context", "optional: title › section\nor an LLM sentence", False),
    ("Embeddings", "providers/\nembeddings.py", False),
    ("Vector store", "Chroma or Qdrant\nUUID ids", False),
]
QUERY = [
    ("Question", "UI → POST /chat/stream\n+ history + options", True),
    ("Transform", "rewrite · multi-query\n· HyDE · decompose", False),
    ("Retrieve", "vectors + BM25\n→ RRF · fetch_k", False),
    ("Rerank", "LLM or cross-encoder\n→ top_k (+ parents)", False),
    ("Generator", "versioned prompt file\n→ RagAnswer (JSON)", False),
    ("Answer", "streamed · quotes checked\n· or \"I don't know\"", False),
]
GOLD_NODES: set[str] = set()  # LangGraph nodes new or changed here (none: same graph)

# The layers a request goes through (Section 6). Section 7: this app is now the client.
API_LAYERS = [
    ("Streamlit UI", "ui/streamlit_app.py\n→ ui/client.py (httpx)", True),
    ("Middleware", "X-Request-ID · timing log\n· errors → one JSON shape", False),
    ("Routes", "/chat/stream · /documents\n+ GET /info · DELETE /documents", True),
    ("Services", "ChatService: one graph\nper set of options", True),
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
    ("API info", "app/api/routes/info.py", "GET /info: settings, menus, prompts, graph"),
    ("CLI", "app/cli.py", "ask, ingest, serve: calls the graph directly"),
    ("UI", "ui/streamlit_app.py", "This app: input and output only, over HTTP"),
    ("UI client", "ui/client.py", "Every call the UI makes: one method per endpoint"),
    ("API client", "scripts/api_client.py", "Streams an answer over HTTP; uploads and polls"),
    ("Experiments", "scripts/compare_*.py", "Retrieval hit rate; prompt versions side by side"),
]

WHATS_DIFFERENT = """
**Section 6 built the API; Section 7 moves this app onto it.** The Streamlit app is now a
*client*: it imports nothing from `app/`, and every action is an HTTP call.

- **Thin UI:** `ui/client.py` has one method per endpoint. Answers stream from
  `POST /chat/stream`, uploads go to `POST /documents` and the app polls the job, and the
  sidebar lists `GET /documents`. A test checks that `ui/` never imports `app/`.
- **The API grew what the UI needs:** `GET /info` (settings, menus, prompts, the graph),
  `DELETE /documents`, per-request `options` (search, reranker, transform, prompt), and
  sources that carry their text and relevance.
- **Menus come from the server:** add a prompt version on the server and it shows up
  here, with no change to the UI.
- **Errors are handled, not crashed on:** API down → how to start it; bad option → the
  API's message; a failure mid-answer → shown in the chat.
- **Two programs:** `uv run python -m app.cli serve` (port 8000), then
  `uv run streamlit run ui/streamlit_app.py` (port 8501).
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


def langgraph_dot(graph: dict) -> str:
    """Draw the server's LangGraph graph: solid = always, dashed = chosen by the router."""
    lines = ['digraph { rankdir=LR; bgcolor="transparent";',
             f'node [fontname="Helvetica", fontcolor="{TEXT}"];',
             f'edge [color="{MUTED}", arrowsize=0.7];']
    for name in graph["nodes"]:
        if name in ("__start__", "__end__"):
            label = "START" if name == "__start__" else "END"
            lines.append(f'"{name}" [label="{label}", shape=circle, style=filled, '
                         f'fillcolor="{PANEL}", color="{EDGE}", fontsize=10];')
        else:
            gold = name in GOLD_NODES
            lines.append(f'"{name}" [shape=box, style="rounded,filled", '
                         f'fillcolor="{"#3A3220" if gold else PANEL}", '
                         f'color="{GOLD if gold else EDGE}"];')
    for edge in graph["edges"]:
        style = 'style=dashed, color="#D4A537"' if edge["conditional"] else ""
        lines.append(f'"{edge["source"]}" -> "{edge["target"]}" [{style}];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------
# The view
# ---------------------------------------------------------------
def render(info: dict, options: dict) -> None:
    """info = GET /info · options = the retrieval options picked in the sidebar."""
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

    st.markdown("#### This app and the API: two programs, one HTTP boundary")
    st.graphviz_chart(pipeline_dot(API_LAYERS, "EVERY CLICK · port 8501 → HTTP → port 8000"),
                      width="stretch")
    st.caption("The UI only collects input and shows output. Everything else (the graph, the "
               "vector store, OpenAI, the settings) lives behind the API.")

    st.markdown("#### The LangGraph flow (sent by the server, GET /info)")
    st.graphviz_chart(langgraph_dot(info["graph"]), width="stretch")
    st.caption("Dashed gold arrows: the router chooses one. Small talk and general questions → "
               "`chat`; company questions → `transform → retrieve → rerank → generate`. "
               "Both reply nodes stream their tokens.")

    prompt = prompt_in_use(info, options)
    st.markdown("#### The answer prompt in use")
    st.caption(f"`prompts/rag_answer.{prompt['version']}.yaml` · {prompt['description']}")
    with st.expander("Show the prompt: system message, then the conversation, then human"):
        st.code(prompt["system"], language="markdown")
        st.code(prompt["human"], language="markdown")

    st.markdown("#### Running with")
    items = config_items(info, options)
    for start in range(0, len(items), 4):  # rows of 4 cards
        for col, (label, value) in zip(st.columns(4), items[start:start + 4], strict=False):
            with col.container(border=True):
                st.caption(label)
                st.markdown(f"`{value}`")

    st.markdown("#### Where each part lives")
    st.table([{"Part": p, "Code": c, "Job": j} for p, c, j in MODULES], hide_index=True)


def prompt_in_use(info: dict, options: dict) -> dict:
    """The rag_answer version picked in the sidebar ("latest" = the newest on the server)."""
    by_version = {p["version"]: p for p in info["prompts"]}
    return by_version.get(options["rag_prompt_version"]) or info["prompts"][-1]


def config_items(info: dict, options: dict) -> list[tuple[str, str]]:
    server = info["settings"]
    return [
        ("API", f"v{info['version']} · /info"),
        ("LLM", server["llm_model"]),
        ("Embeddings", server["embedding_model"]),
        ("Vector DB", server["vector_store"]),
        ("Chunking · context", f"{server['chunking'].split(' ')[0]} · "
                               f"{server['contextual_chunks']}"),
        ("Search", options["retrieval_mode"]),
        ("Reranker", options["reranker"]),
        ("Query transform", options["query_transform"]),
        ("Candidates → top-k", f"{server['fetch_k']} → {server['top_k']}"),
        ("Parent context", "on" if options["parent_context"] else "off"),
        ("Answer prompt", f"rag_answer {prompt_in_use(info, options)['version']}"),
        ("Answer format", "RagAnswer JSON · streamed (SSE)"),
        ("\"I don't know\" below",
         f"relevance {server['min_relevance']}" if options["reranker"] == "llm"
         else "LLM decides"),
        ("API key", "required" if info["api_key_required"] else "off (local use)"),
        ("Upload limit", f"{info['max_upload_mb']} MB"),
        ("Upload folder", server["upload_dir"]),
    ]
