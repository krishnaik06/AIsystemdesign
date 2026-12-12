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
SECTION = "Section 2 · Ingestion Pipeline"
BRANCH = "02-ingestion"
PREVIOUS = "01-basic-rag"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .txt .pdf\n.docx .html .csv", True),
    ("Loaders", "LOADERS registry\n+ clean text", True),
    ("Chunker", "fixed · recursive\n· markdown", True),
    ("Metadata", "page · row · section\ningested_at", True),
    ("Embeddings", "providers/\nembeddings.py", False),
    ("Vector store", "Chroma (folder)", False),
]
QUERY = [
    ("Question", "UI · CLI + history", False),
    ("LangGraph", "graph/builder.py", False),
    ("Retriever", "top-k similarity", False),
    ("Generator", "prompt + ChatOpenAI", False),
    ("Answer", "cites file · page\n· row · section", True),
]

MODULES = [
    ("Settings", "app/config.py", "Every setting, read from .env"),
    ("Providers", "app/providers/", "One factory per service: LLM, embeddings, vector store"),
    ("Loaders", "app/ingestion/loaders.py", "One loader per file type (LOADERS registry)"),
    ("Chunker", "app/ingestion/chunker.py", "Three strategies (STRATEGIES registry)"),
    ("Metadata", "app/ingestion/metadata.py", "source_label(): the citation shown to users"),
    ("Pipeline", "app/ingestion/pipeline.py", "Load → chunk → store with stable ids"),
    ("Retrieval", "app/retrieval/retriever.py", "Find the top-k chunks for a question"),
    ("Generation", "app/generation/", "Prompts, router, chat reply, cited answer"),
    ("Graph", "app/graph/", "LangGraph: state, nodes, builder"),
    ("Interfaces", "app/cli.py · ui/", "CLI (+ inspect) and this app: both call the same graph"),
    ("Experiment", "scripts/compare_chunking.py", "Which chunking strategy retrieves best?"),
]

WHATS_DIFFERENT = """
**Section 1 answered questions; Section 2 makes sure the documents go in well.**
Only the ingestion side changed: the question flow and the LangGraph graph are the same.

- **More file types:** `.docx`, `.html` and `.csv` join `.md`, `.txt` and `.pdf`, through a
  `LOADERS` registry (one function per type). Tables become Markdown, HTML is cleaned.
- **Three chunking strategies:** `fixed`, `recursive` and `markdown` (split by headings),
  chosen with `CHUNK_STRATEGY` in `.env`. Default: `markdown`.
- **Richer metadata on every chunk:** file type, title, page, row, section, `ingested_at`.
- **Better citations:** answers cite *northwind_handbook.md — Leave > Annual leave*
  or *northwind_offices.csv — Row 2* instead of just the file name.
- **Tools to look inside:** `python -m app.cli inspect <file>` shows the chunks, and
  `scripts/compare_chunking.py` scores the strategies on test questions.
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
    for col, (label, value) in zip(st.columns(len(items)), items, strict=True):
        with col.container(border=True):
            st.caption(label)
            st.markdown(f"`{value}`")

    st.markdown("#### Where each part lives")
    st.table([{"Part": p, "Code": c, "Job": j} for p, c, j in MODULES], hide_index=True)


def config_items(settings: Settings) -> list[tuple[str, str]]:
    return [
        ("LLM", settings.llm_model),
        ("Embeddings", settings.embedding_model),
        ("Chunking", settings.chunk_strategy),
        ("Chunk size / overlap", f"{settings.chunk_size} / {settings.chunk_overlap}"),
        ("Top-k", str(settings.top_k)),
    ]
