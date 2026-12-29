# AI System Design: From RAG Chatbot to Production

Build **DocuMind**, a chatbot that answers questions about your documents, one step at a time.
We start with a tiny RAG script, grow it into a clean modular application, add advanced features,
and finally make it production-ready (evaluation, security, observability, deployment).

Full course outline: **[syllabus.md](syllabus.md)**

**Stack:** Python · OpenAI API · LangChain · LangGraph · Chroma · Streamlit · FastAPI · (later) Redis, Docker, Google Cloud (`gcloud`) for deployment

---

## 1. How this repository works

The course is **one project that grows branch by branch**. We build a **working RAG chatbot first**,
then every branch adds one feature or one production capability on top of the one before:

```
main ──► 01-basic-rag ──► 02-ingestion ──► 03-vector-databases ──► 04-advanced-retrieval ──► 05-generation ─────► 06-api ────────────► 07-chat-ui ────────► 08-memory ──► 09-agentic-rag ──► 10-multimodal-rag ──► 11-multi-tenant ──► 12-evaluation ──► 13-testing ──► 14-guardrails ──► 14b-nemo-guardrails ──► 15-performance ──► 16-observability ──► 17-ingestion-workers ──► ...
         working chatbot    better documents    a production vector DB   finding the right chunks    trustworthy answers  an HTTP API  a UI on the API      memory        agents             tables, images, more data    users and tenants  measured    tested         guarded           framework rails         faster, cheaper    visible               scalable ingestion
         (v0.1)                                                                                      (v0.2)                                                 (v0.3)                                                        (v0.4)
```

| # | Branch | What it adds | You learn |
|---|---|---|---|
| – | `main` | Syllabus and this guide | How the course is organized |
| 1 | `01-basic-rag` | Setup, one-file RAG, modular RAG with a LangGraph flow that also handles small talk and general questions, CLI, **Streamlit UI**, offline tests + CI | The RAG pipeline, LangChain components, LangGraph state/nodes/(conditional) edges |
| 2 | `02-ingestion` | DOCX, HTML and CSV loaders, 3 chunking strategies (fixed, recursive, structure-aware), section-aware citations, a chunking experiment | Why parsing and chunking decide answer quality; metadata design |
| 3 | `03-vector-databases` | Qdrant next to Chroma (switch with `VECTOR_STORE`), metadata filtering in the UI and CLI, an ANN recall-vs-speed demo, Docker for a Qdrant server | How ANN search works (IVF, HNSW), choosing a vector DB, filters vs collections |
| 4 | `04-advanced-retrieval` | Hybrid search (BM25 + vectors, RRF), reranking (LLM or local cross-encoder), query transformations (rewrite, multi-query, HyDE, decompose), parent-document and contextual retrieval, a retrieval experiment | Why pure vector search misses things; two-stage retrieval; measuring retrieval |
| 5 | `05-generation` | Prompts as versioned files, structured answers (Pydantic) with checked citations, "I don't know" when the context is weak, streaming in the CLI and UI, a prompt experiment. Tag `v0.2` | Prompt anatomy for RAG; structured output; streaming |
| 6 | `06-api` | FastAPI: `POST /chat` and streaming `POST /chat/stream` (SSE), document upload with background jobs, health checks, one error shape, an optional API key | Designing an API for AI apps: streaming vs polling, schemas, dependency injection, errors |
| 7 | `07-chat-ui` | The Streamlit app becomes a client of the API: streamed answers and uploads over HTTP, menus from `GET /info`, per-request retrieval options, clear errors when the API is down | Keeping the UI thin: one backend, many clients |
| 8 | `08-memory` | Conversations kept on the server (`/sessions`) in SQLite, Redis or Postgres, a context window with a token budget, long conversations summarized, follow-ups rewritten from the stored history, a conversations sidebar and a Memory view. Tag `v0.3` | Short- vs long-term memory, context engineering |
| 9 | `09-agentic-rag` | The graph decides: it routes between the documents, a company database (text-to-SQL, read-only) and web search, grades what it found, retries with a new query or falls back to the web. Or an agent does it: a ReAct loop that calls the same tools. Every answer shows the steps it took | Workflows vs agents, tool calling, ReAct, corrective RAG |
| 10 | `10-multimodal-rag` | Tables in PDFs found by their layout and kept whole; images and charts described by a vision model (the UI shows the picture); CSV files loaded as SQL tables for text-to-SQL over more data; a filter by kind (text, tables, images); a GraphRAG demo | Multi-modal and multi-source RAG, which data goes where, GraphRAG concepts |
| 11 | `11-multi-tenant` | Users with their own API keys and signed tokens (JWT), tenant and group on every chunk, a scope filter inside the vector store that every search must carry, conversations, jobs and images kept per user and tenant, admin and member roles, sign-in in the UI. Tag `v0.4` | Multi-tenancy designs, authentication vs authorization, document-level access control |
| 12 | `12-evaluation` | A golden dataset of 36 checked questions (with "I don't know" ones), retrieval metrics (hit rate, recall@k, MRR) and answer metrics, an LLM-as-judge for faithfulness, relevance and correctness, synthetic questions for review, RAGAS, and a quality gate in CI that fails a pull request when the numbers drop | Retrieval and generation metrics, golden datasets, LLM-as-judge, evals in CI |
| 13 | `13-testing` | The tests designed as a whole: one home for fake providers (a scripted LLM, keyword embeddings), three layers (unit with the network blocked, integration against real Qdrant, Redis and Postgres in Docker, live against OpenAI), answers that vary checked by properties and k-of-n runs, property-based tests, snapshots of what the model is sent, contract tests, a coverage floor in CI | Test layers for AI systems, fakes and contracts, testing non-deterministic outputs |
| 14 | `14-guardrails` | Every input treated as a possible attack: an input guard (injection rules, then an optional LLM classifier) that blocks before the router, documents and web pages screened for hidden instructions, passages fenced and flagged in the prompt, an output guard that redacts secrets and card numbers, removes images and unknown links and checks the answer's numbers, an attack set that measures detection and false alarms in CI | OWASP Top 10 for LLM applications, direct and indirect prompt injection, defence in depth |
| 14b | `14b-nemo-guardrails` | *Optional.* The same guardrails with NVIDIA NeMo Guardrails: NeMo's self check on the input (after our free rules) and on the output (after our redaction), four guards compared on the same attack set, and NeMo's own evaluation: policies, an LLM judge, the bot with and without rails | Guardrail frameworks, evaluating rails with an LLM judge, how far to trust the judge |
| 15 | `15-performance` | Every step timed and every model call priced, an exact-match answer cache (and a semantic one, measured on paraphrases and near misses), parallel searches and batched model calls, model routing (a cheap model for easy questions, a strong one for hard ones), token budgets, cost per request and per user with a daily budget | Performance and cost optimization: measure, then optimize |
| 16 | `16-observability` | JSON logs with one request id everywhere, tracing with LangSmith and OpenTelemetry (spans for every node and model call, to Jaeger or Cloud Trace), Prometheus metrics with a Grafana dashboard and alert rules, Cloud Monitoring alerts, 👍/👎 feedback sent to the trace and turned into test cases | Observability for LLM apps: logs, metrics, traces, feedback |
| 17 | `17-ingestion-workers` | Incremental ingestion (unchanged files skipped, changed ones update only their changed chunks, old chunks deleted), delete one document, re-index after a chunking change, uploads run by RQ workers from a Redis queue, job status in Redis that survives a restart, retries for network and rate-limit errors | Scalable ingestion with background workers: queues, idempotent tasks, incremental indexing |
| 18 | `18-reliability` *(coming)* | Retries with backoff, timeouts and circuit breakers, fallback models with `with_fallbacks()`, rate limiting per user, graceful degradation | Reliability and resilience |
| … | *more coming* | See [syllabus.md](syllabus.md) | v0.5 … v1.0 |

### Getting the code

```bash
git clone https://github.com/krishnaik06/AIsystemdesign.git
cd AIsystemdesign
git branch -r                       # list every section branch on GitHub
git checkout 01-basic-rag           # main has only the guide; the code starts here
cp .env.example .env                # once: add your OPENROUTER_API_KEY (.env is never committed,
                                    #       so it stays in place when you switch branches)
```

### Moving from section to section

Check out each branch in order. After **every** checkout, run `uv sync`: each section can add packages.

| Section | Checkout | Then | Read |
|---|---|---|---|
| 1 · Basic RAG | `git checkout 01-basic-rag` | `uv sync` · `uv run python -m app.cli ingest` | [sections/01-basic-rag/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/01-basic-rag/sections/01-basic-rag/README.md) |
| 2 · Ingestion | `git checkout 02-ingestion` | `uv sync` · `uv run python -m app.cli reset` · `uv run python -m app.cli ingest` | [sections/02-ingestion/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/02-ingestion/sections/02-ingestion/README.md) |
| 3 · Vector DBs | `git checkout 03-vector-databases` | `uv sync` · `uv run python -m app.cli reset` · `uv run python -m app.cli ingest` | [sections/03-vector-databases/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/03-vector-databases/sections/03-vector-databases/README.md) |
| 4 · Retrieval | `git checkout 04-advanced-retrieval` | `uv sync` · copy the new **Retrieval** block from `.env.example` into `.env` | [sections/04-advanced-retrieval/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/04-advanced-retrieval/sections/04-advanced-retrieval/README.md) |
| 5 · Generation | `git checkout 05-generation` | `uv sync` · copy the new **Generation** block from `.env.example` into `.env` | [sections/05-generation/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/05-generation/sections/05-generation/README.md) |
| 6 · API | `git checkout 06-api` | `uv sync` · copy the new **API** block from `.env.example` into `.env` · `uv run python -m app.cli serve` | [sections/06-api/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/06-api/sections/06-api/README.md) |
| 7 · Chat UI | `git checkout 07-chat-ui` | `uv sync` · start the API: `uv run python -m app.cli serve` · then, in a second terminal, `uv run streamlit run ui/streamlit_app.py` | [sections/07-chat-ui/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/07-chat-ui/sections/07-chat-ui/README.md) |
| 8 · Memory | `git checkout 08-memory` | `uv sync` · copy the new **Memory** block from `.env.example` into `.env` · then start the API and the UI as in 7 | [sections/08-memory/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/08-memory/sections/08-memory/README.md) |
| 9 · Agentic RAG | `git checkout 09-agentic-rag` | `uv sync` · copy the new **Agentic RAG** block from `.env.example` into `.env` · `uv run python -m app.cli db` · then start the API and the UI as in 7 | [sections/09-agentic-rag/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/09-agentic-rag/sections/09-agentic-rag/README.md) |
| 10 · Multi-modal | `git checkout 10-multimodal-rag` | `uv sync` · copy the new **Multi-modal RAG** block from `.env.example` into `.env` · `uv run python -m app.cli reset` · `uv run python -m app.cli ingest` · then start the API and the UI as in 7 | [sections/10-multimodal-rag/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/10-multimodal-rag/sections/10-multimodal-rag/README.md) |
| 11 · Users and tenants | `git checkout 11-multi-tenant` | `uv sync` · copy the new **Users and tenants** block from `.env.example` into `.env` (`AUTH=on`, a `JWT_SECRET`) · `uv run python -m app.cli users demo` · `reset`, then `ingest` the sample and `data/tenants/` as in the section README | [sections/11-multi-tenant/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/11-multi-tenant/sections/11-multi-tenant/README.md) |
| 12 · Evaluation | `git checkout 12-evaluation` | `uv sync` · `uv run python -m evals.run --free` (no key needed) · with a key: `uv run python -m evals.run` · optional: `JUDGE_MODEL` from the new **Evaluation** block of `.env.example` | [sections/12-evaluation/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/12-evaluation/sections/12-evaluation/README.md) |
| 13 · Testing | `git checkout 13-testing` | `uv sync` · `uv run pytest` · integration: `docker compose up -d qdrant redis postgres`, then `uv run --extra redis --extra postgres pytest --integration -m integration` · with a key: `uv run pytest --live -m live` | [sections/13-testing/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/13-testing/sections/13-testing/README.md) |
| 14 · Guardrails | `git checkout 14-guardrails` | `uv sync` · copy the new **Guardrails** block from `.env.example` into `.env` (the defaults are on) · `uv run python -m evals.attacks` (no key needed) · then start the API and the UI as in 7 | [sections/14-guardrails/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/14-guardrails/sections/14-guardrails/README.md) |
| 14b · NeMo Guardrails (optional) | `git checkout 14b-nemo-guardrails` | `uv sync --extra nemo` · `uv run python -m evals.attacks --compare` (API key) · `INPUT_GUARD=nemo NEMO_OUTPUT_CHECK=true` in `.env` to run the app with NeMo | [sections/14b-nemo-guardrails/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/14b-nemo-guardrails/sections/14b-nemo-guardrails/README.md) |
| 15 · Performance and cost | `git checkout 15-performance` | `uv sync` · copy the new **Performance and cost** block from `.env.example` into `.env` · `uv run python -m app.cli ask "..." --trace` shows each step's time and the cost · `uv run python -m evals.perf` (API key) | [sections/15-performance/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/15-performance/sections/15-performance/README.md) |
| 16 · Observability | `git checkout 16-observability` | `uv sync` · copy the new **Observability** block from `.env.example` into `.env` · `docker compose up -d prometheus grafana jaeger` · `TRACING=otel LOG_FORMAT=json uv run python -m app.cli serve` · 👍/👎 in the UI, then `uv run python -m evals.feedback` | [sections/16-observability/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/16-observability/sections/16-observability/README.md) |
| 17 · Ingestion workers | `git checkout 17-ingestion-workers` | `uv sync --extra workers` · copy the new **Ingestion workers** block from `.env.example` into `.env` · `uv run python -m app.cli ingest` twice (the second time: unchanged) · for workers: `docker compose up -d redis qdrant`, `INGEST_QUEUE=redis VECTOR_STORE=qdrant` for `serve` and `uv run python -m app.workers` | [sections/17-ingestion-workers/README.md](https://github.com/krishnaik06/AIsystemdesign/blob/17-ingestion-workers/sections/17-ingestion-workers/README.md) |

**Why `reset` before `ingest`?** Sections 2 and 3 change how chunks are cut and identified, so the
chunks stored by the previous section don't match the new ones. `reset` empties the vector store
first, so old and new chunks don't sit side by side. (Sections 4 to 9 keep the same chunks, so no
reset is needed, unless you switch on `CONTEXTUAL_CHUNKS`.)

**Releases** are tags: `git checkout v0.2` gives you the app exactly as it was at the end of
Section 5, `git checkout v0.3` at the end of Section 8, and `git checkout v0.4` (feature-complete)
at the end of Section 11.

In each section: read its `README.md`, run the code, do the exercises, then check out the next branch.

### See what each section changed

**The difference between two branches is the lesson:**

```bash
git diff 01-basic-rag 02-ingestion --stat                # which files changed
git diff 01-basic-rag 02-ingestion -- app/               # the code changes
git diff 02-ingestion 03-vector-databases -- app/        # the next step
git diff 03-vector-databases 04-advanced-retrieval -- app/
git diff 04-advanced-retrieval 05-generation -- app/ prompts/
git diff 05-generation 06-api -- app/
git diff 06-api 07-chat-ui -- ui/ app/api/
git diff 07-chat-ui 08-memory -- app/memory/ app/api/ ui/
git diff 08-memory 09-agentic-rag -- app/graph/ app/tools/ prompts/
git diff 09-agentic-rag 10-multimodal-rag -- app/ingestion/ app/tools/ prompts/
git diff 10-multimodal-rag 11-multi-tenant -- app/auth/ app/api/ app/retrieval/
git diff 11-multi-tenant 12-evaluation -- evals/ prompts/ .github/
git diff 12-evaluation 13-testing -- tests/ .github/
git diff 13-testing 14-guardrails -- app/guardrails/ app/graph/guards.py prompts/
git diff 14-guardrails 14b-nemo-guardrails -- app/guardrails/ evals/
git diff 14b-nemo-guardrails 15-performance -- app/usage/ app/cache/ app/graph/ evals/
git diff 15-performance 16-observability -- app/observability/ app/api/ observability/
git diff 16-observability 17-ingestion-workers -- app/ingestion/ app/workers/ app/api/
```

### Tips

| Situation | Command |
|---|---|
| Which branch am I on? | `git branch --show-current` |
| Get the latest version of a section | `git checkout 17-ingestion-workers && git pull` |
| `git checkout` says *"pathspec '09-…' did not match"* | Your clone doesn't know the new branch yet: `git fetch origin`, then check out again |
| Still *"did not match"* after `git fetch` | The repo was cloned with `--single-branch` or `--depth 1`, so it follows only one branch. Run `git remote set-branches origin "*"`, then `git fetch origin`, then check out again |
| `git checkout` refuses: *"your local changes would be overwritten"* | Keep them: `git stash` (bring back later with `git stash pop`) · or throw them away: `git restore .` |
| Try your own changes without touching the course branch | `git checkout -b my-03 03-vector-databases` |
| Back to the course overview | `git checkout main` |

---

## 2. Where things are

```
.
├── README.md            ← you are here (the map)
├── syllabus.md          ← the full course outline
├── sections/            ← lecture notes + hands-on scripts, one folder per section
│   ├── 01-basic-rag/
│   ├── 02-ingestion/
│   ├── 03-vector-databases/
│   ├── 04-advanced-retrieval/
│   ├── 05-generation/
│   ├── 06-api/
│   ├── 07-chat-ui/
│   ├── 08-memory/
│   ├── 09-agentic-rag/
│   ├── 10-multimodal-rag/
│   ├── 11-multi-tenant/
│   ├── 12-evaluation/
│   ├── 13-testing/
│   ├── 14-guardrails/
│   ├── 14b-nemo-guardrails/
│   ├── 15-performance/
│   ├── 16-observability/
│   └── 17-ingestion-workers/
├── app/                 ← the DocuMind application (grows every section)
│   ├── api/             ← the HTTP API: FastAPI routes, schemas, services (from 06)
│   ├── auth/            ← users, API keys, tokens and access rules: who may see what (from 11)
│   ├── cache/           ← the answer cache: exact and semantic (from 15)
│   ├── guardrails/      ← input and output guards, document screening: every input may attack (from 14); NeMo Guardrails in nemo_config/ (14b)
│   ├── memory/          ← conversations: session stores, context window, summaries (from 08)
│   ├── observability/   ← JSON logs, Prometheus metrics, LangSmith and OpenTelemetry tracing, 👍/👎 feedback (from 16)
│   ├── tools/           ← web search and the company database, for the graph and the agent (from 09)
│   ├── usage/           ← time, tokens and cost per request; prices; the per-user ledger (from 15)
│   └── workers/         ← the ingestion queue, job statuses and RQ workers: python -m app.workers (from 17)
├── evals/               ← the golden dataset, metrics, an LLM judge and the CI quality gate (from 12); perf.py, cache_eval.py (15); feedback.py: 👎 → test cases (16)
├── prompts/             ← every prompt as a versioned YAML file (from 05)
├── ui/                  ← the Streamlit chat app (from 07: a client of the API, ui/client.py)
├── tests/               ← automated tests: unit (offline, fake models), integration/ and live/ (from 13)
├── scripts/             ← helper scripts (e.g. check your setup)
├── data/sample/         ← sample documents to chat with
├── data/database/       ← the company database's tables, as SQL (from 09) and CSV files (from 10)
├── data/tenants/        ← documents for a second company and an HR-only group (from 11)
├── data/attacks/        ← documents that attack DocuMind, for the guardrails demos (from 14): never ingest them for real
├── data/eval/           ← question sets for experiments (from 02)
├── .github/workflows/   ← CI: lint, tests and integration tests on every push (13), evals on every PR (12)
├── observability/       ← Prometheus config and alert rules, the Grafana dashboard, Cloud Monitoring alerts (from 16)
├── docker-compose.yml   ← optional servers: Qdrant (from 03), Redis and Postgres (from 08), Prometheus, Grafana and Jaeger (16); Redis is also the ingestion queue (17)
├── pyproject.toml       ← dependencies (managed by uv)
└── .env.example         ← copy to .env and add your OpenAI API key
```

**Rule of thumb:**
- `sections/NN-*/README.md` = the **step guide**: what's missing → theory → what you build → try it → exercises → what's next.
- `app/` = **the real product code**. Each section adds or upgrades a few modules.
- `tests/` = proof that it works. `uv run pytest -q` needs **no API key**.

---

## 3. Quick start

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/), an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
# 1. Install dependencies into a local .venv
uv sync

# 2. Configure
cp .env.example .env          # then put your OPENROUTER_API_KEY in .env

# 3. Check everything works
uv run python scripts/check_setup.py

# 4. Run the tests (offline, free)
uv run pytest -q
```

Then chat with your documents, in the browser or the terminal:

```bash
uv run streamlit run ui/streamlit_app.py        # browser UI → click "Process Documents"
                                                # (from 07 the UI calls the API: start `serve` first)

uv run python -m app.cli ingest                 # or: documents → chunks → vectors
uv run python -m app.cli chat                   #     and ask questions in the terminal
                                                # (from 08 each chat is saved: `sessions`, `chat --session ID`)
                                                # (from 09 `--trace` shows routes, grades and retries; `--agent`)
                                                # (from 10 `--content-type table` searches only tables)

uv run python -m app.cli serve                  # from 06: the HTTP API → http://localhost:8000/docs
```

---

## 4. How the application flows (big picture)

DocuMind has two flows. Keep this picture in mind; every section improves one of the boxes.

```mermaid
flowchart LR
    subgraph Ingestion ["1 · Ingestion (offline)"]
        A[Files: PDF / DOCX / HTML / CSV / MD] --> B[Loaders] --> C[Chunker] --> D[Embedder] --> E[(Vector Store)]
    end
    subgraph Query ["2 · Query (online, per question)"]
        Q[User question] --> R[Retriever] --> G[Generator: prompt + LLM] --> ANS[Answer + sources]
    end
    E -. similar chunks .-> R
```

| Step | Module | Job |
|---|---|---|
| Load | `app/ingestion/loaders.py` | Read files into LangChain `Document`s (text + metadata). From 10: PDF tables as tables, images described by a vision model |
| Chunk | `app/ingestion/chunker.py` | Split documents into chunks (fixed, recursive or by section) |
| Embed | `app/providers/embeddings.py` | `OpenAIEmbeddings`: turn text into vectors |
| Store | `app/providers/vectorstore.py` | `Chroma` or `Qdrant`: save vectors and search them |
| Retrieve | `app/retrieval/` | Find the right chunks: vector or hybrid (BM25) search, then rerank (from 04) |
| Generate | `app/generation/` | Prompt template + `ChatOpenAI` → answer (from 05: versioned prompt files → a structured answer with checked citations, streamed) |
| Serve | `app/api/` | (from 06) FastAPI: `/chat`, streamed `/chat/stream`, `/documents` uploads, `/health` |
| UI | `ui/` | (from 07) A thin client: every click is an HTTP call to the API (`ui/client.py`) |
| Remember | `app/memory/` | (from 08) Conversations kept on the server; each prompt gets a summary + the latest messages, within a token budget |
| Look elsewhere | `app/tools/` | (from 09) Web search and a read-only company database (text-to-SQL), returned as passages like any document |
| Orchestrate | `app/graph/` | A LangGraph graph: `route` → small talk and general questions (`chat`) or `retrieve → generate` (from 04: `transform → retrieve → rerank → generate`; from 09: four routes, grading and retries, or an agent) |

### The two design patterns used everywhere

**1. Factories for outside services.** The LLM, embeddings and vector store are each created in
exactly **one function** (`get_llm()`, `get_embeddings()`, `get_vector_store()`). Everything else
uses LangChain's standard interfaces, so changing a model or a vector database touches one file.

**2. The flow is a graph.** The question-answering flow is a LangGraph `StateGraph`:
a shared **state** (question, documents, answer) passes through small **nodes** (one function per step).
New features = new nodes and edges, so the flow stays readable as it grows:

```
v0.1:   START → route ─┬─► chat ─────────────────────────────► END
                       └─► retrieve → generate ──────────────► END
v0.2:   START → route ─┬─► chat ─────────────────────────────► END
                       └─► transform → retrieve → rerank → generate → END
v0.3:   the v0.2 graph, unchanged: memory works AROUND it. The server loads the session,
        passes summary + latest messages in as `history`, then saves the turn.
09:     START → route ─┬─► chat ─────────────────────────────────────────► END
                       ├─► database ──────────────────────────► generate → END
                       ├─► web_search ────────────────────────► generate
                       └─► transform → retrieve → rerank → grade ─┬─► generate
                                         ▲                        ├─► retry ─┐
                                         └────────────────────────┼──────────┘
                                                                  └─► web_search
        or ORCHESTRATION=agent:   START → agent ⇄ tools → generate → END   (ReAct)
```

---

## 5. Suggested study loop for each section

1. Read the section's `README.md` (theory first).
2. Watch the lecture videos.
3. Run the code and break things on purpose.
4. Do the exercises at the end of the section README.
5. `git checkout` the next branch and compare with `git diff`.

Happy building! 🚀
