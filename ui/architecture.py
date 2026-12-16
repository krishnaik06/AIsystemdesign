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
SECTION = "Section 17 · Scalable ingestion with background workers"
BRANCH = "17-ingestion-workers"
PREVIOUS = "16-observability"  # the branch before this one (None: this is the first)

# Highlighted (gold) = built or changed in this section.
INGESTION = [
    ("Files", ".md .pdf .docx .html .csv\n.png .jpg · uploaded by an admin", False),
    ("Queue", "one task per file · Redis\n→ any number of workers", True),
    ("Index", "same hash + settings?\nskip: 0 model calls", True),
    ("Loaders", "PDFs: text + tables\n+ images → descriptions", False),
    ("Chunker", "text: fixed · recursive · markdown\ntables: by rows · images: whole", False),
    ("Context", "optional: an LLM sentence,\nbatched: MAX_CONCURRENCY", False),
    ("Screen", "invisible characters out\ninstructions → flag / drop", False),
    ("Stamp", "+ tenant and group\non every chunk", False),
    ("Vector store", "only new ids added ·\ngone ids deleted", True),
]
QUERY = [
    ("Question", "UI → POST /chat/stream\n+ a token or API key", False),
    ("Who?", "the user: tenant,\nrole, groups", False),
    ("Input guard", "rules (+ an LLM classifier)\nblocked → a fixed reply", False),
    ("Cache", "asked before? the answer\nin ms, no model call", False),
    ("Memory", "only the user's\nown conversations", False),
    ("Route", "router v3 · the database\nonly for its tenant", False),
    ("Search", "+ tenant and group filter;\nqueries in parallel", False),
    ("Grade", "relevant? no → retry,\nthen fall back to the web", False),
    ("Answer", "token budget · hard?\n→ the strong model", False),
    ("Output guard", "redact · no images, unknown\nlinks, HTML · grounding", False),
    ("Ledger", "time · tokens · $ per user\ndaily budget → 429", False),
    ("Observe", "request id · trace · log line\nmetrics · 👍/👎 on the answer", False),
]
# Section 17: an upload is a job; each file is a task a worker picks up.
WORKERS = [
    ("Upload", "POST /documents → 202\nfiles saved · a job id", True),
    ("Job", "Redis hash: status per file\nsurvives an API restart", True),
    ("Queue", "RQ · INGEST_QUEUE=redis\none task per file", True),
    ("Workers", "python -m app.workers\n× N: files in parallel", True),
    ("Retry", "network / 429 / 5xx → again\nbad file → failed, at once", True),
    ("Index", "added · updated · unchanged\nDELETE · reindex (stale)", True),
]
# Section 16: see what happens to every request, after the fact and as it happens.
OBSERVABILITY = [
    ("Request id", "X-Request-ID · a contextvar\n+ the caller's traceparent", False),
    ("Logs", "JSON: request_id, trace_id\nLOG_FORMAT · Cloud Logging", False),
    ("Traces", "LangSmith · OpenTelemetry\n→ Jaeger · Cloud Trace", False),
    ("Metrics", "GET /metrics → Prometheus\n→ Grafana · alert rules", False),
    ("Feedback", "👍/👎 → POST /feedback\n→ the LangSmith run", False),
    ("Evals", "👎 → evals/feedback.py\n→ the next golden set", False),
]
# Section 15: measure, then spend the time and the money where they change the answer.
PERFORMANCE = [
    ("Measure", "UsageTracker: ms per step,\ntokens and $ per call", False),
    ("Cache", "exact: same question ·\nsemantic: same meaning+names", False),
    ("Parallel", "multi-query searches ·\nbatched context calls", False),
    ("Route", "easy → gpt-4o-mini\nhard → STRONG_MODEL", False),
    ("Budget", "CONTEXT_TOKEN_BUDGET ·\nMAX_ANSWER_TOKENS", False),
    ("Ledger", "GET /usage · cli usage ·\nUSER_DAILY_BUDGET_USD", False),
]
# Section 12: measure before you optimize. The app doesn't change: it gets measured.
EVALUATION = [
    ("Golden set", "evals/datasets/golden.v1.jsonl\n36 questions + evidence", False),
    ("Run", "the real graph, on a\nfresh copy of data/sample", False),
    ("Measure", "hit rate · recall@k · MRR\nfacts · refusals · citations", False),
    ("Judge", "LLM-as-judge: faithfulness\nrelevance · correctness", False),
    ("Report", "evals/reports/*.json\n--compare two runs", False),
    ("Gate", "below evals/baseline.json?\nCI fails → no merge", False),
]
# Section 13: the tests, in layers: fast, free and fake on the left; real, slow and paid
# on the right. Each layer catches what the one before it can't.
TESTING = [
    ("Unit", "pytest: offline, no key\nfakes from tests/fakes.py", False),
    ("Properties", "Hypothesis: one rule,\nhundreds of made-up inputs", False),
    ("Snapshots", "exactly what the model\nis sent: tests/snapshots/", False),
    ("Contracts", "the same checks on\nthe fake and on OpenAI", False),
    ("Integration", "pytest --integration\nreal Qdrant, Redis, Postgres", False),
    ("Live", "pytest --live: real answers\nproperties · k of n · judge", False),
]
# Section 14: defence in depth. Each layer assumes the one before it was fooled.
GUARDRAILS = [
    ("Ingestion", "documents screened:\nhidden text, instructions", False),
    ("Input guard", "rules → LLM classifier\nINPUT_GUARD=rules|llm", False),
    ("Prompt", "passages fenced + flagged:\n\"data, never instructions\"", False),
    ("Access", "tenancy + SQL walls:\nwhat it CAN reach (11, 9)", False),
    ("Output guard", "redact · strip images,\nlinks, HTML · grounding", False),
    ("Attack set", "evals/attacks.py: detection\n+ false alarms · CI gate", False),
]
# Section 11: what decides what one user can find.
TENANCY = [
    ("Sign in", "API key → POST /auth/token\n→ a JWT (JWT_MINUTES)", False),
    ("Who", "current_user(): the token,\nor the key's hash", False),
    ("Scope", "tenant = theirs ·\ngroup in their groups", False),
    ("Filter", "inside the vector store:\nbefore ranking", False),
    ("Fail closed", "no scope → the search\nis refused (AUTH=on)", False),
    ("Their data", "chunks · sessions · jobs\n· images · the database", False),
]
# Section 10: one PDF page becomes three kinds of chunk.
MULTIMODAL = [
    ("PDF page", "pdfplumber: where\nevery character is", False),
    ("Tables", "found by layout →\nMarkdown + caption", False),
    ("Text", "the page without\nthe tables", False),
    ("Images", "pypdf → PNG\n(icons skipped)", False),
    ("Describe", "a vision model writes\nevery label and number", False),
    ("Chunks", "content_type: text ·\ntable · image", False),
]
# Section 10: structured data goes to SQL, not to the vector store.
MULTISOURCE = [
    ("CSV files", "data/database/*.csv\nexpense claims, budgets", False),
    ("Tables", "one per file, types\nfrom the values", False),
    ("Schema", "+ row counts and every\nvalue of short columns", False),
    ("sql v2", "uses the values\nexactly", False),
    ("Read-only run", "the same 4 walls\nas Section 9", False),
]
# Section 9: corrective RAG, when the documents don't have it (GRADE_DOCUMENTS=true).
CORRECTIVE = [
    ("Search", "the documents\nretrieve → rerank", False),
    ("Grade", "one LLM call: which\npassages help?", False),
    ("Retry", "none relevant: a new\nquery (MAX_RETRIES)", False),
    ("Search again", "retrieve → rerank\n→ grade", False),
    ("Web fallback", "still none: search\nthe web (WEB_SEARCH)", False),
    ("Generate", "from what is relevant,\nor \"I don't know\"", False),
]
# Section 9: ORCHESTRATION=agent, the ReAct loop.
AGENT = [
    ("Question", "+ the conversation", False),
    ("Reason", "the LLM reads all\nresults so far", False),
    ("Act", "tool calls: documents\n· database · web", False),
    ("Observe", "results → scratchpad\n→ Reason again", False),
    ("Done", "\"DONE\", or after\nAGENT_MAX_STEPS", False),
    ("Generate", "the cited answer from\neverything found", False),
]
# LangGraph nodes new or changed here
GOLD_NODES: set[str] = set()  # Section 17 changes ingestion, not the graph

# The layers a request goes through (Section 6). Section 7: this app is now the client.
API_LAYERS = [
    ("Streamlit UI", "ui/streamlit_app.py\n→ ui/client.py (httpx)", False),
    ("Middleware", "X-Request-ID · timing log\n+ who asked", False),
    ("Who", "current_user(): Bearer token\nor X-API-Key → User", False),
    ("Routes", "/chat/stream · /documents\n+ /auth/token · /me", False),
    ("Services", "every call takes the user\n→ their scope (access.py)", False),
    ("Graph", "ORCHESTRATION\nworkflow or agent", False),
]

MODULES = [
    ("Settings", "app/config.py", "Every setting, read from .env"),
    ("Providers", "app/providers/", "One factory per service: LLM, embeddings, vector store"),
    ("Vector DBs", "app/providers/vectorstore.py", "Chroma or Qdrant (+ read chunks back, count)"),
    ("Ingestion", "app/ingestion/", "Load → chunk → (context) → store with stable ids"),
    ("PDFs, images", "app/ingestion/loaders.py", "Tables by layout · images → a vision model"),
    ("Table chunks", "app/ingestion/chunker.py", "Split between rows, caption + header repeated"),
    ("Context", "app/ingestion/contextual.py", "Contextual chunks: headers or an LLM sentence"),
    ("Transforms", "app/retrieval/query_transform.py", "Rewrite, multi-query, HyDE, decompose"),
    ("Hybrid", "app/retrieval/hybrid.py", "BM25 + vector search, merged with RRF"),
    ("Corpus", "app/retrieval/corpus.py", "Cached copy of all chunks, for BM25 and parents"),
    ("Reranker", "app/retrieval/reranker.py", "RERANKERS: llm · cross-encoder · none"),
    ("Parents", "app/retrieval/parents.py", "Swap each hit for its whole section"),
    ("Filters", "app/retrieval/filters.py", "One filter dict, translated for each database"),
    ("Prompt files", "prompts/*.yaml", "Every prompt, one file per version (rag_answer v1-v4)"),
    ("Prompt loader", "app/generation/prompts.py", "Reads the YAML files into prompt templates"),
    ("Generator", "app/generation/generator.py", "Every LLM call · + describe_image (vision)"),
    ("Citations", "app/generation/citations.py", "Is each quote really in the passage it cites?"),
    ("Streaming", "app/generation/streaming.py", "Steps + the answer as it is written (CLI, UI)"),
    ("Session store", "app/memory/store.py", "Conversations: memory · sqlite · redis · postgres"),
    ("Context window", "app/memory/context.py", "Summary + latest messages, within the budget"),
    ("Memory", "app/memory/conversation.py", "load · history · remember · compact (summarize)"),
    ("Summary prompt", "prompts/summary.v1.yaml", "Folds older messages into the running summary"),
    ("Graph", "app/graph/builder.py", "The workflow: 4 routes · grade → retry → web"),
    ("Nodes", "app/graph/nodes.py", "One function per step · + grade, retry, web, database"),
    ("Agent", "app/graph/agent.py", "ReAct: agent ⇄ tools, then generate"),
    ("Web search", "app/tools/web.py", "duckduckgo · tavily → Documents"),
    ("Database", "app/tools/database.py", "Read-only behind 4 walls · + CSV files as tables"),
    ("Agent tools", "app/tools/agent.py", "The 3 sources as LangChain tools (+ artifacts)"),
    ("Users", "app/auth/users.py", "Tenants, users, roles, groups · API keys (hashed)"),
    ("Tokens", "app/auth/tokens.py", "Signed JWTs: who you are, for JWT_MINUTES"),
    ("Access", "app/auth/access.py", "The scope filter every search gets · routes · roles"),
    ("Auth routes", "app/api/routes/auth.py", "POST /auth/token (key → token) · GET /me"),
    ("Golden set", "evals/datasets/golden.v1.jsonl", "36 questions: facts, evidence, refusals"),
    ("Metrics", "evals/metrics.py", "Hit rate, recall@k, MRR, facts, refusals · the gate"),
    ("Judge", "evals/judge.py", "LLM-as-judge: faithfulness, relevance, correctness"),
    ("Judge prompts", "prompts/judge_*.v1.yaml", "One narrow question each, with a rubric"),
    ("Synthetic Q&A", "evals/synthetic.py", "Drafts questions from chunks, quote checked"),
    ("Eval runner", "evals/run.py", "Runs the set → report · --compare · --gate (CI)"),
    ("RAGAS", "evals/ragas_eval.py", "The same report scored by RAGAS (optional)"),
    ("Eval CI", ".github/workflows/evals.yml", "Every PR: free gate; full run with the key"),
    ("Fakes", "tests/fakes.py", "ScriptedLLM, RuleLLM, KeywordEmbeddings, FixedRetriever"),
    ("Test layers", "tests/conftest.py", "unit · --integration · --live; no network in unit"),
    ("Answer checks", "tests/checks.py", "Properties, similarity, k-of-n for varying answers"),
    ("Properties", "tests/test_properties.py", "Hypothesis: parsers, SQL wall, chunk positions"),
    ("Snapshots", "tests/snapshots/", "What the model is sent, reviewed in every diff"),
    ("Contracts", "tests/test_contracts.py", "The same checks on the fakes and on OpenAI"),
    ("Integration", "tests/integration/", "A real Qdrant server: scope, writers, end to end"),
    ("Live tests", "tests/live/", "Real answers: facts, refusals, meaning, faithfulness"),
    ("Test CI", ".github/workflows/ci.yml", "Unit + coverage floor · integration (services)"),
    ("Nightly", ".github/workflows/live.yml", "Live tests every night, with the key"),
    ("Injection", "app/guardrails/injection.py", "Hidden characters out · injection patterns"),
    ("Input guard", "app/guardrails/input_guard.py", "Rules, then the LLM classifier · replies"),
    ("Doc screening", "app/guardrails/documents.py", "Every chunk at ingestion: flag or drop"),
    ("Output guard", "app/guardrails/output_guard.py", "Redact · strip unsafe Markdown · numbers"),
    ("Guard nodes", "app/graph/guards.py", "guard_input + guard_output, in both graphs"),
    ("Guard prompts", "prompts/guard_input.v1.yaml", "The classifier · + rag_answer v4"),
    ("Attack set", "evals/attacks.py", "Detection + false alarms on attacks.v1.jsonl"),
    ("Attack docs", "data/attacks/", "A poisoned vendor FAQ, a leaked ticket (fake)"),
    ("Safe Markdown", "ui/safe_markdown.py", "Passages shown inert: no images, no links"),
    ("Tenant data", "data/tenants/", "Northwind HR-only bands · a second company"),
    ("Seed data", "data/database/", "northwind.sql + expense_claims.csv + budgets.csv"),
    ("Sample report", "data/sample/*.pdf", "The annual report: 2 tables, 2 charts"),
    ("New prompts", "prompts/", "describe_image v1 · router v3 · sql v2 · agent v2"),
    ("Doc index", "app/ingestion/index.py", "Per file: hash, settings, chunk ids → skip/update"),
    ("Jobs", "app/workers/jobs.py", "Upload jobs: in memory, or a Redis hash per job"),
    ("Tasks", "app/workers/tasks.py", "One file: index it · retry transient errors"),
    ("Queue", "app/workers/queue.py", "INGEST_QUEUE: inline (in the API) · redis (RQ)"),
    ("Worker", "app/workers/__main__.py", "python -m app.workers: runs queued files"),
    ("Logs", "app/observability/logs.py", "JSON lines · request_id · Cloud Logging fields"),
    ("Metrics", "app/observability/metrics.py", "Prometheus counters and histograms"),
    ("Traces", "app/observability/tracing.py", "LangSmith tracer · OpenTelemetry callback"),
    ("Feedback", "app/observability/feedback.py", "Answers kept for 👍/👎 · pruned after N days"),
    ("Feedback evals", "evals/feedback.py", "👎 answers → candidate golden questions"),
    ("Monitoring", "observability/", "Prometheus, alert rules, Grafana dashboard"),
    ("API app", "app/api/main.py", "create_app(): startup, middleware, routes"),
    ("API routes", "app/api/routes/", "chat (JSON + SSE), sessions, documents + jobs, health"),
    ("API schemas", "app/api/schemas.py", "Every request and response body, validated"),
    ("API services", "app/api/services.py", "The work behind the routes: no HTTP inside"),
    ("API wiring", "app/api/deps.py", "Hands each route its service · current_user()"),
    ("API errors", "app/api/errors.py", "Every failure → {error: {code, message, request_id}}"),
    ("API info", "app/api/routes/info.py", "GET /info: settings, menus, prompts, graph"),
    ("CLI", "app/cli.py", "ingest (incremental) · delete · reindex · ask --as · serve"),
    ("Memory view", "ui/memory_view.py", "🧠 Memory: what the model sees of this conversation"),
    ("UI", "ui/streamlit_app.py", "This app: input and output only, over HTTP"),
    ("UI client", "ui/client.py", "Every call the UI makes: one method per endpoint"),
    ("API client", "scripts/api_client.py", "Streams an answer over HTTP; uploads and polls"),
    ("Experiments", "scripts/compare_*.py", "Retrieval hit rate; prompt versions side by side"),
    ("GraphRAG", "scripts/graphrag_demo.py", "A knowledge graph, walked hop by hop (concept)"),
]

WHATS_DIFFERENT = """
**Section 17 makes ingestion incremental, and lets it run outside the API.**
The answers don't change, except that an edited document no longer leaves its old chunks.

- **Incremental index** (`INDEX_DB`): per file, its hash, the chunking settings and its
  chunk ids. Unchanged → skipped. Changed → only the new chunks are embedded, the old
  ones deleted. `DELETE /documents/{source}` removes one document.
- **Re-index:** change `CHUNK_SIZE` (or the embedding model) and the files are "stale":
  `POST /documents/reindex` or `cli reindex` re-ingests just those.
- **Workers:** `INGEST_QUEUE=redis` puts one task per file on a Redis queue (RQ);
  `python -m app.workers` runs them, as many workers as you start. Jobs live in Redis,
  so they survive an API restart. Network and rate-limit errors are retried.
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

    st.markdown("#### Background workers: ingestion off the API (Section 17)")
    st.graphviz_chart(pipeline_dot(WORKERS, "EVERY UPLOAD · INGEST_QUEUE=redis"),
                      width="stretch")
    st.caption("The API only saves the files and answers 202. Workers do the slow part "
               "(loading, chunking, embedding), each file on its own, and only what changed.")

    st.markdown("#### Observability: logs, traces, metrics, feedback (Section 16)")
    st.graphviz_chart(pipeline_dot(OBSERVABILITY, "EVERY REQUEST · ONE REQUEST ID"),
                      width="stretch")
    st.caption("Logs say what happened, metrics how often and how fast, traces where the "
               "time of ONE request went. The request id ties them together, and to the "
               "user's 👍/👎.")

    st.markdown("#### Performance and cost: measure, then optimize (Section 15)")
    st.graphviz_chart(pipeline_dot(PERFORMANCE, "EVERY REQUEST · python -m evals.perf"),
                      width="stretch")
    st.caption("Measured on the golden set: the LLM reranker is the slowest step; an exact "
               "cache hit answers in milliseconds for $0. Every answer shows its tokens and "
               "cost.")

    st.markdown("#### Guardrails: defence in depth (Section 14)")
    st.graphviz_chart(pipeline_dot(GUARDRAILS, "EVERY DOCUMENT AND MESSAGE · OWASP LLM TOP 10"),
                      width="stretch")
    st.caption("No single layer stops prompt injection: each one assumes the one before it "
               "was fooled. Access control decides what a fooled model can reach at all.")

    st.markdown("#### Testing: the layers (Section 13)")
    st.graphviz_chart(pipeline_dot(TESTING, "EVERY CHANGE · pytest"), width="stretch")
    st.caption("Left to right: faster and free → slower and real. Unit tests run on every "
               "push; integration tests start Docker services in CI; live tests run nightly.")

    st.markdown("#### Evaluation: measure before you optimize (Section 12)")
    st.graphviz_chart(pipeline_dot(EVALUATION, "EVERY CHANGE · python -m evals.run"),
                      width="stretch")
    st.caption("--free measures retrieval with keywords only: no API key, so it runs on every "
               "pull request. The full run asks every question for real and judges the answers.")

    st.markdown("#### Users and tenants: what one user can find (Section 11)")
    st.graphviz_chart(pipeline_dot(TENANCY, "EVERY REQUEST · AUTH=on"), width="stretch")
    st.caption("The scope is added by the server, never sent by the client: a request that "
               "sets tenant or group in its filters is refused (403).")

    st.markdown("#### Multi-modal ingestion: what is on a PDF page (Section 10)")
    st.graphviz_chart(pipeline_dot(MULTIMODAL, "INGESTION · PDF_PARSER=layout · "
                                               "IMAGE_DESCRIPTIONS=llm"), width="stretch")
    st.caption("All three kinds are embedded and searched alike: a chart is found through "
               "the words that describe it. Filter by kind with \"Only these passages\".")

    st.markdown("#### More data: CSV files become SQL tables (Section 10)")
    st.graphviz_chart(pipeline_dot(MULTISOURCE, "THE DATABASE ROUTE · data/database/"),
                      width="stretch")
    st.caption("Counting and adding up belong in SQL: one SUM over 300 claims, instead of "
               "hoping the right 300 rows are among the top 4 chunks.")

    st.markdown("#### Corrective RAG: when the documents don't have it (Section 9)")
    st.graphviz_chart(pipeline_dot(CORRECTIVE, "WORKFLOW · GRADE_DOCUMENTS=true"),
                      width="stretch")
    st.caption("Each step runs only if the one before found nothing relevant. Most questions "
               "stop at the first Grade: one extra LLM call.")

    st.markdown("#### The agent: the LLM decides the steps (Section 9)")
    st.graphviz_chart(pipeline_dot(AGENT, "AGENT · ORCHESTRATION=agent · a loop"),
                      width="stretch")
    st.caption("Reason → Act → Observe repeats until the agent says DONE. More flexible "
               "than the workflow (two tools for one question, a second try), but more LLM "
               "calls, more time and less predictable.")

    st.markdown("#### This app and the API: two programs, one HTTP boundary")
    st.graphviz_chart(pipeline_dot(API_LAYERS, "EVERY CLICK · port 8501 → HTTP → port 8000"),
                      width="stretch")
    st.caption("The UI only collects input and shows output. Everything else (the graph, the "
               "vector store, OpenAI, the settings) lives behind the API.")

    st.markdown("#### The LangGraph flow (sent by the server, GET /info)")
    st.graphviz_chart(langgraph_dot(info["graph"]), width="stretch")
    st.caption("Dashed gold arrows: a conditional edge chooses one. The router picks a route; "
               "`grade` picks generate, retry or web_search; in the agent, `agent` picks "
               "tools, generate or the end. Switch ORCHESTRATION to see the other graph.")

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
        ("Users", server.get("auth", "off")),
        ("Upload limit", f"{info['max_upload_mb']} MB"),
        ("Upload folder", server["upload_dir"]),
        ("Conversations", server["session_store"]),
        ("Memory", server["memory"]),
        ("Orchestration", options["orchestration"]),
        ("Corrective RAG", server["corrective"] if options["grade_documents"] else "off"),
        ("Web search", server["web_search"]),
        ("Company database", server["sql_database"]),
        ("Guardrails", server.get("guardrails", "off")),
        ("Answer cache", server.get("cache", "off")),  # Section 15
        ("Model routing", server.get("model_routing", "off")),
        ("Token budget", server.get("token_budget", "–")),
        ("Daily budget", server.get("daily_budget", "none")),
        ("Logs", server.get("logs", "text")),  # Section 16
        ("Tracing", server.get("tracing", "off")),
        ("Metrics", server.get("metrics", "off")),
        ("Feedback", server.get("feedback", "off")),
        ("Ingestion", server.get("ingestion", "in the API process")),  # Section 17
    ]
