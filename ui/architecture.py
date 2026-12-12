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
SECTION = "Section 1 · Basic RAG"
BRANCH = "01-basic-rag"
PREVIOUS = None  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md · .txt · .pdf", True),
    ("Loaders", "ingestion/loaders.py", True),
    ("Chunker", "recursive · 800 / 150", True),
    ("Embeddings", "providers/embeddings.py", True),
    ("Vector store", "Chroma (folder)", True),
]
QUERY = [
    ("Question", "UI · CLI + history", True),
    ("LangGraph", "graph/builder.py", True),
    ("Retriever", "top-k similarity", True),
    ("Generator", "prompt + ChatOpenAI", True),
    ("Answer", "+ cited sources", True),
]

MODULES = [
    ("Settings", "app/config.py", "Every setting, read from .env"),
    ("Providers", "app/providers/", "One factory per service: LLM, embeddings, vector store"),
    ("Ingestion", "app/ingestion/", "Load files → chunk → store with stable ids"),
    ("Retrieval", "app/retrieval/retriever.py", "Find the top-k chunks for a question"),
    ("Generation", "app/generation/", "Prompts, router, chat reply, cited answer"),
    ("Graph", "app/graph/", "LangGraph: state, nodes, builder"),
    ("Interfaces", "app/cli.py · ui/", "CLI and this Streamlit app: both call the same graph"),
]

WHATS_DIFFERENT = """
**This is the starting point**: the first complete, working version of DocuMind (v0.1).

- **A full RAG pipeline:** load → chunk → embed → store, then retrieve → generate a cited answer.
- **A LangGraph flow with a router:** company questions go to `retrieve → generate`;
  small talk **and general questions** (coding, definitions, writing) go to `chat`.
- **Memory of the conversation:** the last 10 messages go into every prompt.
- **Two front ends, one brain:** the CLI and this UI call the same graph.
- **Tested offline:** fake models, no API key needed.

**Updates since the first release:** the router also sends *general* questions to the chat
node, which answers them from the model's own knowledge (company facts still come only from
the documents), and this Architecture view was added.
"""


# ---------------------------------------------------------------
# Drawing helpers (Graphviz DOT, rendered by st.graphviz_chart)
# ---------------------------------------------------------------
def node(name: str, label: str, sub: str, highlight: bool) -> str:
    fill, border, color = ("#3A3220", GOLD, GOLD) if highlight else (PANEL, EDGE, TEXT)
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
        ("Chunk size / overlap", f"{settings.chunk_size} / {settings.chunk_overlap}"),
        ("Top-k", str(settings.top_k)),
    ]
