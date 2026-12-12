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
SECTION = "Section 5 · Generation"
BRANCH = "05-generation"
PREVIOUS = "04-advanced-retrieval"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .txt .pdf\n.docx .html .csv", False),
    ("Loaders", "LOADERS registry\n+ clean text", False),
    ("Chunker", "fixed · recursive\n· markdown", False),
    ("Context", "optional: title › section\nor an LLM sentence", False),
    ("Embeddings", "providers/\nembeddings.py", False),
    ("Vector store", "Chroma or Qdrant\nUUID ids", False),
]
QUERY = [
    ("Question", "UI · CLI\n+ history", False),
    ("Transform", "rewrite · multi-query\n· HyDE · decompose", False),
    ("Retrieve", "vectors + BM25\n→ RRF · fetch_k", False),
    ("Rerank", "LLM or cross-encoder\n→ top_k (+ parents)", False),
    ("Generator", "versioned prompt file\n→ RagAnswer (JSON)", True),
    ("Answer", "streamed · quotes checked\n· or \"I don't know\"", True),
]
GOLD_NODES = {"generate"}  # LangGraph nodes new or changed here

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
    ("Interfaces", "app/cli.py · ui/", "CLI (ask --trace, prompts) and this app: same graph"),
    ("Experiments", "scripts/compare_*.py", "Retrieval hit rate; prompt versions side by side"),
]

WHATS_DIFFERENT = """
**Section 4 found the right chunks; Section 5 turns them into an answer you can trust.**
Retrieval is unchanged. The `generate` step is rebuilt, and the app becomes **v0.2**.

- **Prompts are files:** every prompt is in `prompts/<name>.<version>.yaml`, not in Python.
  The answer prompt has two versions: `v1` (Section 1) and `v2`, rebuilt from the four parts
  of a RAG prompt: role, rules, context, output format. Pick one with `RAG_PROMPT_VERSION`.
- **Structured answers:** the model returns a `RagAnswer` (Pydantic): `answerable`,
  `answer`, and `citations` with an exact quote from each passage used.
- **Checked citations:** each quote is looked up in its passage: ✓ found or ⚠️ not found.
- **"I don't know":** if even the best chunk scores below `MIN_RELEVANCE`, the app says so
  without calling the LLM; otherwise the model can set `answerable` to false.
- **Streaming:** steps, then the answer word by word, in this app and in the CLI.
- **See and compare:** `python -m app.cli prompts`, the **Answer prompt** picker in the
  sidebar, and `scripts/compare_prompts.py` to score v1 against v2.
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
    ]
