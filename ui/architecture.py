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
SECTION = "Section 3 · Vector Databases"
BRANCH = "03-vector-databases"
PREVIOUS = "02-ingestion"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .txt .pdf\n.docx .html .csv", False),
    ("Loaders", "LOADERS registry\n+ clean text", False),
    ("Chunker", "fixed · recursive\n· markdown", False),
    ("Metadata", "page · row · section\ningested_at", False),
    ("Embeddings", "providers/\nembeddings.py", False),
    ("Vector store", "Chroma or Qdrant\nUUID ids", True),
]
QUERY = [
    ("Question", "+ \"Search only in\"\nfilter", True),
    ("LangGraph", "graph/builder.py", False),
    ("Retriever", "top-k\n+ metadata filters", True),
    ("Generator", "prompt + ChatOpenAI", False),
    ("Answer", "cites file · page\n· row · section", False),
]

MODULES = [
    ("Settings", "app/config.py", "Every setting, read from .env"),
    ("Providers", "app/providers/", "One factory per service: LLM, embeddings, vector store"),
    ("Vector DBs", "app/providers/vectorstore.py", "BUILDERS: Chroma or Qdrant, picked in .env"),
    ("Loaders", "app/ingestion/loaders.py", "One loader per file type (LOADERS registry)"),
    ("Chunker", "app/ingestion/chunker.py", "Three strategies (STRATEGIES registry)"),
    ("Metadata", "app/ingestion/metadata.py", "source_label(): the citation shown to users"),
    ("Pipeline", "app/ingestion/pipeline.py", "Load → chunk → store with stable ids"),
    ("Retrieval", "app/retrieval/retriever.py", "Find the top-k chunks for a question"),
    ("Filters", "app/retrieval/filters.py", "One filter dict, translated for each database"),
    ("Generation", "app/generation/", "Prompts, router, chat reply, cited answer"),
    ("Graph", "app/graph/", "LangGraph: state, nodes, builder"),
    ("Interfaces", "app/cli.py · ui/", "CLI (+ inspect) and this app: both call the same graph"),
    ("Experiments", "scripts/compare_chunking.py · ann_demo.py",
     "Chunking strategies; exact vs approximate (IVF) search"),
    ("Qdrant server", "docker-compose.yml", "docker compose up -d → Qdrant on port 6333"),
]

WHATS_DIFFERENT = """
**Section 2 put better chunks in; Section 3 is about the database that stores and searches them.**
The ingestion side and the LangGraph graph are unchanged.

- **Two vector databases, one switch:** `VECTOR_STORE=chroma` or `qdrant` in `.env`. A
  `BUILDERS` registry in `providers/vectorstore.py` builds either; the rest of the app doesn't care.
- **Qdrant three ways:** a local folder (no server), `:memory:` (tests), or a server via
  `QDRANT_URL` (`docker compose up -d`, or Qdrant Cloud with `QDRANT_API_KEY`).
- **Metadata filters:** search only some files or file types. One neutral filter dict is
  translated for Chroma, Qdrant or the in-memory store. Try **"Search only in"** in the sidebar,
  or `--source` / `--file-type` on the CLI.
- **UUID chunk ids:** still stable (a hash of the chunk), now in a format Qdrant accepts.
- **New tools:** `python -m app.cli stats`, and `scripts/ann_demo.py` shows how approximate
  search (IVF) trades a little recall for a lot of speed.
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
            gold = name == "route"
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
               "`chat`; company questions → `retrieve → generate`.")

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
        ("Collection", settings.collection_name),
        ("Chunking", settings.chunk_strategy),
        ("Chunk size / overlap", f"{settings.chunk_size} / {settings.chunk_overlap}"),
        ("Top-k", str(settings.top_k)),
    ]
