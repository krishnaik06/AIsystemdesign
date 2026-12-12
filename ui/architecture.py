"""
The "Architecture" view of the Streamlit app: how DocuMind is built in THIS section.

Each branch has its own version of this file: the diagrams highlight (in gold) what the
section changed, and "What's different" explains the change from the previous branch.
The LangGraph diagram is drawn from the running graph itself, so it always matches the code.
"""

import streamlit as st

from app.config import Settings

GOLD, PANEL, EDGE, TEXT, MUTED = "#D4A537", "#2A2B30", "#4A4B52", "#E6E4E0", "#9E9B95"

# ---------------------------------------------------------------
# What this section is (edit these per branch)
# ---------------------------------------------------------------
SECTION = "Section 4 · Advanced Retrieval"
BRANCH = "04-advanced-retrieval"
PREVIOUS = "03-vector-databases"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .txt .pdf\n.docx .html .csv", False),
    ("Loaders", "LOADERS registry\n+ clean text", False),
    ("Chunker", "fixed · recursive\n· markdown", False),
    ("Context", "optional: title › section\nor an LLM sentence", True),
    ("Embeddings", "providers/\nembeddings.py", False),
    ("Vector store", "Chroma or Qdrant\nUUID ids", False),
]
QUERY = [
    ("Question", "UI · CLI\n+ history", False),
    ("Transform", "rewrite · multi-query\n· HyDE · decompose", True),
    ("Retrieve", "vectors + BM25\n→ RRF · fetch_k", True),
    ("Rerank", "LLM or cross-encoder\n→ top_k (+ parents)", True),
    ("Generator", "prompt +\nChatOpenAI", False),
    ("Answer", "cites sources\n+ relevance", False),
]
GOLD_NODES = {"transform", "retrieve", "rerank"}  # LangGraph nodes new or changed here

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
    ("Generation", "app/generation/", "All prompts, router, chat reply, cited answer"),
    ("Graph", "app/graph/", "route → transform → retrieve → rerank → generate"),
    ("Interfaces", "app/cli.py · ui/", "CLI (ask --trace) and this app: the same graph"),
    ("Experiment", "scripts/compare_retrieval.py", "Hit rate of keywords, vector, hybrid, rerank"),
]

WHATS_DIFFERENT = """
**Section 3 stored the chunks well; Section 4 finds the RIGHT ones.** Plain vector search
misses exact terms ("Torstraße 88", "MFA"), synonyms ("PTO" vs "paid leave") and
multi-part questions. Ingestion and the databases are unchanged (one optional extra).

- **Hybrid search:** vector search + **BM25** keyword search, merged with **Reciprocal Rank
  Fusion**. `RETRIEVAL_MODE=hybrid` (default) or `vector`.
- **Reranking:** fetch `FETCH_K=20` candidates, then a reranker keeps the best `TOP_K`.
  `RERANKER=llm` (OpenAI, default), `cross-encoder` (local model, `uv sync --extra rerank`)
  or `none`. Sources now show each chunk's relevance score.
- **Query transformations:** a new `transform` node: follow-ups are rewritten as standalone
  questions, plus `multi-query`, `hyde` or `decompose` (`QUERY_TRANSFORM`).
- **Parent documents and contextual chunks:** `PARENT_CONTEXT=true` sends the whole section
  around each hit; `CONTEXTUAL_CHUNKS=headers|llm` adds a "where am I?" line before embedding.
- **See and compare:** pick techniques under **Settings** in the sidebar, run
  `python -m app.cli ask "..." --trace`, or score them all with `scripts/compare_retrieval.py`.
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

    st.markdown("#### The LangGraph flow (drawn from the running app)")
    st.graphviz_chart(langgraph_dot(graph), width="stretch")
    st.caption("Dashed gold arrows: the router chooses one. Small talk and general questions → "
               "`chat`; company questions → `transform → retrieve → rerank → generate`.")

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
    ]
