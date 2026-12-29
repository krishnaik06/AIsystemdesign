# AI System Design: From RAG Chatbot to Production

**Course project:** **DocuMind**, a chatbot that answers questions about your company's documents. Every section adds one feature or one production capability to the same codebase, so by the end you have a deployed, monitored, tested and secured system.

**Format:** each section has 🎓 theory (concepts, trade-offs, diagrams) and 🛠️ practice (code added to the repo). Each section ends with a git tag (`v0.1`, `v0.2`, …) so you can jump in at any point.

**Estimated length:** about 22–26 hours of video (roughly 35% theory, 65% hands-on).

**Tech stack:** Python · OpenAI API (chat + embeddings) · **LangChain** (loaders, splitters, prompts, vector stores) · **LangGraph** (the RAG flow as a graph, later agents) · Chroma → Qdrant · FastAPI · Streamlit · Redis/Postgres · Docker · **Google Cloud** (`gcloud` CLI) for deployment and every cloud service.

---

## How the code is organized (it stays the same for the whole course)

Every folder has one job. To swap a component (one OpenAI model for another, Chroma → Qdrant), you change one small function and nothing else.

```
documind/
├── app/
│   ├── config.py              # all settings in one place (pydantic-settings + .env)
│   ├── main.py                # FastAPI entry point
│   │
│   ├── providers/             # "plugs" for outside services: one factory function each
│   │   ├── llm.py             #   get_llm()          → ChatOpenAI
│   │   ├── embeddings.py      #   get_embeddings()   → OpenAIEmbeddings
│   │   └── vectorstore.py     #   get_vector_store() → Chroma (later Qdrant)
│   │
│   ├── ingestion/             # documents → chunks → vectors
│   │   ├── loaders.py
│   │   ├── chunker.py
│   │   └── pipeline.py
│   │
│   ├── retrieval/             # question → relevant chunks
│   │   ├── retriever.py
│   │   ├── hybrid.py
│   │   ├── reranker.py
│   │   └── query_transform.py
│   │
│   ├── generation/            # chunks + question → answer
│   │   ├── prompts.py
│   │   └── generator.py
│   │
│   ├── graph/                 # LangGraph: the "orchestra conductor"
│   │   ├── state.py           #   what flows between steps (question, history, route, documents, answer)
│   │   ├── nodes.py           #   one function per step (route, chat, retrieve, generate, ...)
│   │   └── builder.py         #   wires the nodes into a graph
│   │
│   ├── memory/                # chat history and sessions (added later)
│   ├── tools/                 # tools for agentic RAG: web search, SQL (added later)
│   ├── guardrails/            # input/output safety (added later)
│   ├── cache/                 # semantic cache (added later)
│   ├── observability/         # logging, tracing, metrics (added later)
│   │
│   └── api/
│       ├── routes/            # chat.py, documents.py, health.py
│       └── schemas.py         # request/response models
│
├── workers/                   # background ingestion jobs
├── evals/                     # golden datasets + evaluation scripts
├── tests/                     # unit/ and integration/
├── ui/                        # Streamlit chat app
├── docker/ , docker-compose.yml , .github/workflows/
└── pyproject.toml
```

**The two patterns to learn:**

1. **Factories.** LangChain already defines common interfaces (`BaseChatModel`, `Embeddings`, `VectorStore`). We create each component in exactly one function, and the rest of the code only uses the interface.

```python
# app/providers/llm.py
from langchain_openai import ChatOpenAI

def get_llm(settings) -> ChatOpenAI:
    return ChatOpenAI(model=settings.llm_model, temperature=settings.temperature,
                      api_key=settings.openrouter_api_key.get_secret_value(),
                      base_url=settings.openrouter_base_url)
```

2. **A graph of small steps.** The RAG flow is a LangGraph graph. Every new feature is a new node or edge, so the flow stays easy to read.

```
v0.1:   START → route ─┬─► chat ─────────────────────────────► END
                       └─► retrieve → generate ──────────────► END
v0.3:   START → route ─┬─► chat
                       └─► rewrite_question → retrieve → generate → END
v0.4:   START → route ─┬─► chat
                       ├─► retrieve → grade_documents ─┬─► generate → END
                       └─► web_search ─────────────────┘
```

---

## Part 1: Build a basic RAG chatbot (first!)

### Section 1: A working RAG chatbot, end to end
- 🎓 What we're building, and what "AI system design" means beyond calling an LLM API. A tour of the final architecture.
- 🎓 RAG in one picture: **Load → Chunk → Embed + Store → Retrieve → Generate**. Why RAG instead of fine-tuning.
- 🛠️ Setup: `uv`, an OpenAI API key, `.env`, central `config.py`, and `check_setup.py`.
- 🛠️ `naive_rag.py` (about 60 lines of LangChain): the whole pipeline in one file.
- 🎓 Why a single file breaks down, and LangGraph basics: state, nodes, edges.
- 🛠️ **Refactor into modules**: `providers/`, `ingestion/`, `retrieval/`, `generation/`, and the RAG flow as a LangGraph graph in `graph/`.
- 🛠️ Routing with a conditional edge: small talk and general questions go to a `chat` node, questions about the company go to `retrieve → generate`. Chat history in every prompt.
- 🛠️ A CLI (`ingest` / `ask` / `chat`) and a **Streamlit chat UI**: knowledge-base sidebar, cited sources, response time.
- 🛠️ Offline tests with fake models, plus CI on every push.
- 🏷️ Tag `v0.1`: a working RAG chatbot you can see in the browser.

---

## Part 2: Making the RAG chatbot good

### Section 2: The ingestion pipeline in depth
- 🎓 Document loaders for PDF, DOCX, HTML, Markdown and tables, and why parsing quality decides answer quality.
- 🎓 Chunking strategies: fixed-size, recursive, semantic, document-structure-aware. How chunk size and overlap trade off.
- 🎓 Metadata design (source, page, section, date, owner) for filtering and citations.
- 🛠️ Upgrade `loaders.py` (DOCX, HTML, tables) and make the chunking strategy in `chunker.py` configurable.
- 🛠️ Experiment: compare 3 chunking strategies on the same question set.

### Section 3: Vector databases
- 🎓 How ANN search works (HNSW and IVF, intuition only) and the recall vs speed trade-off.
- 🎓 Comparing Chroma, Qdrant, pgvector, Pinecone and Weaviate, and when to use which.
- 🛠️ Add Qdrant (`langchain-qdrant`) to the `get_vector_store()` factory, then switch with one config line.
- 🛠️ Metadata filtering and namespaces/collections.

### Section 4: Advanced retrieval
- 🎓 Where retrieval fails: vocabulary mismatch, multi-part questions, "lost in the middle".
- 🛠️ Hybrid search: BM25 + vectors with Reciprocal Rank Fusion (`hybrid.py`).
- 🛠️ Reranking with a cross-encoder (`reranker.py`).
- 🛠️ Query transformations: rewriting, multi-query, HyDE, decomposition (`query_transform.py`).
- 🛠️ Parent-document and contextual retrieval.

### Section 5: Generation and prompt engineering for RAG
- 🎓 Prompt anatomy: system prompt, context block, instructions, output format.
- 🛠️ Prompt templates kept in `prompts.py`, versioned and separate from the code.
- 🛠️ Citations: answers carry source and page references.
- 🛠️ Structured outputs with Pydantic, plus "I don't know" behaviour when the context is weak.
- 🛠️ Streaming tokens.
- 🏷️ Tag `v0.2`: a high-quality RAG core.

---

## Part 3: Turning it into an application

### Section 6: API layer with FastAPI
- 🎓 Designing an API for AI apps: sync vs async, streaming (SSE) vs polling.
- 🛠️ `POST /chat` (streaming), `POST /documents` (upload), `GET /health`.
- 🛠️ Dependency injection: routes receive services, and services receive providers.
- 🛠️ Error handling and request validation with `schemas.py`.

### Section 7: Chat UI, connected to the API
- 🛠️ Point the Streamlit app (from Section 1) at the FastAPI backend: streamed answers, uploads through the API.
- 🎓 Keeping the UI "thin": all the logic lives behind the API.

### Section 8: Conversational memory and context engineering
- 🎓 Short-term memory (the chat window) vs long-term memory (user facts).
- 🎓 Context engineering: what goes into the context window, in what order, and within what budget.
- 🛠️ Rewrite follow-up questions into standalone queries ("What about its pricing?" → a full question).
- 🛠️ Session store in Redis, then Postgres. Summarize history when it gets long.
- 🏷️ Tag `v0.3`: a full-stack chatbot with memory.

---

## Part 4: Adding intelligent features

### Section 9: Agentic RAG
- 🎓 Workflows vs agents, tool calling, and the ReAct pattern.
- 🛠️ Query routing: decide between the vector DB, web search, a SQL database or answering directly.
- 🛠️ Corrective RAG / Self-RAG: grade the retrieved docs, retry, or fall back to web search.
- 🛠️ Grow the LangGraph graph with conditional edges (routing, grading, retries) and add tools in `tools/`.
- 🎓 When **not** to use agents: cost, latency and unpredictability.

### Section 10: Multi-modal and multi-source RAG (optional/advanced)
- 🛠️ Tables and images in PDFs, plus a text-to-SQL tool.
- 🎓 GraphRAG and knowledge graphs: concepts and when they help.

### Section 11: Multi-user and multi-tenant design
- 🎓 Authentication (JWT/API keys) and document-level access control.
- 🛠️ Per-user/tenant metadata filters, so a user never retrieves another tenant's chunks.
- 🏷️ Tag `v0.4`: a feature-complete product.

---

## Part 5: Making it production-ready

### Section 12: Evaluation, measuring before you optimize
- 🎓 Retrieval metrics (recall@k, MRR) and generation metrics (faithfulness, answer relevance).
- 🛠️ Build a golden dataset, including synthetic Q&A generation.
- 🛠️ RAGAS and LLM-as-judge scripts in `evals/`.
- 🛠️ Run evals in CI: block a merge if quality drops.

### Section 13: Testing AI systems in depth
- 🛠️ Unit tests that use fake LLM/embedding providers (the payoff of the base classes).
- 🛠️ Integration tests with a real vector DB in Docker.
- 🎓 Testing non-deterministic outputs.

### Section 14: Guardrails and security
- 🎓 OWASP Top 10 for LLMs: prompt injection, data leakage, insecure output handling.
- 🛠️ An input guard (injection/topic checks) and an output guard (PII redaction, grounding check) in `guardrails/`.
- 🛠️ Treat retrieved documents as untrusted (indirect prompt injection).

### Section 15: Performance and cost optimization
- 🎓 Where the latency goes: embedding, retrieval, reranking, generation.
- 🛠️ A semantic cache (`cache/`) and an exact-match cache.
- 🛠️ Async everywhere, plus batching embeddings.
- 🛠️ Model routing: a cheap model for easy queries and a strong model for hard ones. Token budgeting.
- 🛠️ Cost tracking per request and per user.

### Section 16: Observability
- 🎓 Logs vs metrics vs traces, and why LLM apps need tracing.
- 🛠️ Structured logging and request IDs.
- 🛠️ Tracing with Langfuse/LangSmith or OpenTelemetry: see every retrieval and prompt.
- 🛠️ Metrics dashboards (Prometheus + Grafana): latency p95, tokens, cost, error rate.
- 🛠️ On Google Cloud: logs and traces in Cloud Logging and Cloud Trace (OpenTelemetry), alerts in Cloud Monitoring.
- 🛠️ A user-feedback (👍/👎) loop stored for later evals.

### Section 17: Scalable ingestion with background workers
- 🎓 Why uploads shouldn't block the API, and how queues work.
- 🛠️ Celery/RQ + Redis workers in `workers/`, with job status tracking. On Google Cloud they run as Cloud Run services or jobs, with Memorystore for Redis.
- 🛠️ Incremental updates, deletes and re-indexing strategies.

### Section 18: Reliability and resilience
- 🛠️ Retries with backoff, timeouts and circuit breakers.
- 🛠️ Fallback models with LangChain's `with_fallbacks()` (primary model fails → switch to a backup model).
- 🛠️ Rate limiting per user, plus graceful degradation.

### Section 19: Containerization and deployment
- 🛠️ Dockerfiles (multi-stage) and `docker-compose` for the API, worker, Qdrant, Redis, Postgres and UI.
- 🛠️ CI/CD with GitHub Actions: lint → test → eval → build → deploy (to Google Cloud, with Workload Identity Federation instead of stored keys).
- 🛠️ Deploy to **Google Cloud** with the `gcloud` CLI: images in Artifact Registry, the API, worker and UI on Cloud Run, secrets in Secret Manager, Postgres on Cloud SQL, Redis on Memorystore.
- 🎓 Kubernetes and autoscaling concepts. Self-hosted vs API models (vLLM, GPUs).
- 🏷️ Tag `v1.0`: production-ready DocuMind 🚀

---

## Part 6: System design mastery

### Section 20: System design case studies and interview prep
- 🎓 A framework for answering an AI system design question: requirements → estimates → architecture → deep dives → trade-offs.
- 🎓 Case studies: enterprise search assistant, customer-support bot, coding assistant, a RAG serving 10M documents.
- 🎓 Capacity estimation: QPS, tokens/day, storage for vectors, cost per month.

### Section 21: Capstone and what's next
- 🛠️ Capstone: extend DocuMind with one new feature, then evaluate and deploy it.
- 🎓 Next steps: fine-tuning embeddings, MCP servers, multi-agent systems.

---

## How the project grows

| Version | Sections | What you have |
|---|---|---|
| v0.1 | 1 | A modular RAG chatbot with a CLI and a Streamlit UI |
| v0.2 | 2–5 | High-quality retrieval and cited answers |
| v0.3 | 6–8 | API, UI and memory |
| v0.4 | 9–11 | Agentic, multi-source, multi-tenant |
| v1.0 | 12–19 | Tested, evaluated, secured, observable and deployed |
