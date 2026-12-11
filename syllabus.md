# AI System Design: From RAG Chatbot to Production

**Course project:** **DocuMind**, a chatbot that answers questions about your company's documents. Every section adds one feature or one production capability to the same codebase, so by the end you have a deployed, monitored, tested and secured system.

**Format:** each section has 🎓 theory (concepts, trade-offs, diagrams) and 🛠️ practice (code added to the repo). Each section ends with a git tag (`v0.1`, `v0.2`, …) so you can jump in at any point.

**Estimated length:** about 25–30 hours of video (roughly 35% theory, 65% hands-on).

---

## How the code is organized (it stays the same for the whole course)

Every folder has one job. To swap a vendor (OpenAI → Ollama, Chroma → Qdrant), you change one file and nothing else.

```
documind/
├── app/
│   ├── config.py              # all settings in one place (pydantic-settings + .env)
│   ├── main.py                # FastAPI entry point
│   │
│   ├── providers/             # "plugs" for outside services, swappable
│   │   ├── llm/               #   base.py, openai_llm.py, ollama_llm.py
│   │   ├── embeddings/        #   base.py, openai_embed.py, hf_embed.py
│   │   └── vectorstore/       #   base.py, chroma_store.py, qdrant_store.py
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
│   ├── memory/                # chat history and sessions
│   ├── agents/                # tools, routing, agentic RAG (added later)
│   ├── guardrails/            # input/output safety (added later)
│   ├── cache/                 # semantic cache (added later)
│   ├── observability/         # logging, tracing, metrics (added later)
│   │
│   ├── services/
│   │   └── chat_service.py    # the "orchestra conductor" that wires the modules together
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

**The one pattern to learn:** every provider has a small base class, and the rest of the code depends only on that base class.

```python
# app/providers/llm/base.py
from abc import ABC, abstractmethod

class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str: ...

# app/providers/llm/openai_llm.py
class OpenAILLM(BaseLLM):
    def generate(self, prompt: str) -> str:
        ...  # call the API

# app/providers/llm/__init__.py — a factory that reads the config
def get_llm(settings) -> BaseLLM:
    return {"openai": OpenAILLM, "ollama": OllamaLLM}[settings.llm_provider](settings)
```

---

## Part 1: Foundations and the first working chatbot

### Section 1: Course introduction and setup
- 🎓 What "AI system design" means and how it differs from "calling an LLM API". A tour of the final architecture diagram.
- 🎓 How to follow the course: git tags, one repo, step-by-step growth.
- 🛠️ Install Python, `uv` and VS Code, create the project skeleton, and set up `.env` and `config.py`.

### Section 2: The building blocks of LLM apps (theory-heavy)
- 🎓 Tokens, context windows, temperature, and how cost and latency scale.
- 🎓 Embeddings and vector similarity (cosine and dot product), with a visual intuition.
- 🎓 Why we need RAG: hallucinations, knowledge cutoffs and private data. RAG vs fine-tuning vs long context.
- 🎓 The RAG flow: **Ingest → Index → Retrieve → Augment → Generate**.
- 🛠️ Notebook: embed 10 sentences, then find the nearest neighbours by hand with NumPy.

### Section 3: Build v0, a naive RAG in one file
- 🛠️ `naive_rag.py` (about 80 lines): load a PDF, split it, embed it, store it in Chroma, retrieve, and answer.
- 🎓 Why a single file breaks down: it's hard to test, hard to swap parts and hard to scale.
- 🛠️ **Refactor into modules**: `providers/`, `ingestion/`, `retrieval/`, `generation/`, `services/chat_service.py`.
- 🏷️ Tag `v0.1`: a working CLI chatbot.

---

## Part 2: Making the RAG chatbot good

### Section 4: The ingestion pipeline in depth
- 🎓 Document loaders for PDF, DOCX, HTML, Markdown and tables, and why parsing quality decides answer quality.
- 🎓 Chunking strategies: fixed-size, recursive, semantic, document-structure-aware. How chunk size and overlap trade off.
- 🎓 Metadata design (source, page, section, date, owner) for filtering and citations.
- 🛠️ `loaders.py`, `chunker.py` (a configurable strategy) and `pipeline.py`. Idempotent re-ingestion using content hashes.
- 🛠️ Experiment: compare 3 chunking strategies on the same question set.

### Section 5: Vector databases
- 🎓 How ANN search works (HNSW and IVF, intuition only) and the recall vs speed trade-off.
- 🎓 Comparing Chroma, Qdrant, pgvector, Pinecone and Weaviate, and when to use which.
- 🛠️ Add `qdrant_store.py` behind the same `BaseVectorStore`, then switch with one config line.
- 🛠️ Metadata filtering and namespaces/collections.

### Section 6: Advanced retrieval
- 🎓 Where retrieval fails: vocabulary mismatch, multi-part questions, "lost in the middle".
- 🛠️ Hybrid search: BM25 + vectors with Reciprocal Rank Fusion (`hybrid.py`).
- 🛠️ Reranking with a cross-encoder (`reranker.py`).
- 🛠️ Query transformations: rewriting, multi-query, HyDE, decomposition (`query_transform.py`).
- 🛠️ Parent-document and contextual retrieval.

### Section 7: Generation and prompt engineering for RAG
- 🎓 Prompt anatomy: system prompt, context block, instructions, output format.
- 🛠️ Prompt templates kept in `prompts.py`, versioned and separate from the code.
- 🛠️ Citations: answers carry source and page references.
- 🛠️ Structured outputs with Pydantic, plus "I don't know" behaviour when the context is weak.
- 🛠️ Streaming tokens.
- 🏷️ Tag `v0.2`: a high-quality RAG core.

---

## Part 3: Turning it into an application

### Section 8: API layer with FastAPI
- 🎓 Designing an API for AI apps: sync vs async, streaming (SSE) vs polling.
- 🛠️ `POST /chat` (streaming), `POST /documents` (upload), `GET /health`.
- 🛠️ Dependency injection: routes receive services, and services receive providers.
- 🛠️ Error handling and request validation with `schemas.py`.

### Section 9: Chat UI
- 🛠️ A Streamlit chat app that streams answers, shows source citations and uploads documents.
- 🎓 Keeping the UI "thin": all the logic lives behind the API.

### Section 10: Conversational memory and context engineering
- 🎓 Short-term memory (the chat window) vs long-term memory (user facts).
- 🎓 Context engineering: what goes into the context window, in what order, and within what budget.
- 🛠️ Rewrite follow-up questions into standalone queries ("What about its pricing?" → a full question).
- 🛠️ Session store in Redis, then Postgres. Summarize history when it gets long.
- 🏷️ Tag `v0.3`: a full-stack chatbot with memory.

---

## Part 4: Adding intelligent features

### Section 11: Agentic RAG
- 🎓 Workflows vs agents, tool calling, and the ReAct pattern.
- 🛠️ Query routing: decide between the vector DB, web search, a SQL database or answering directly.
- 🛠️ Corrective RAG / Self-RAG: grade the retrieved docs, retry, or fall back to web search.
- 🛠️ Build the agent graph with LangGraph in the `agents/` module.
- 🎓 When **not** to use agents: cost, latency and unpredictability.

### Section 12: Multi-modal and multi-source RAG (optional/advanced)
- 🛠️ Tables and images in PDFs, plus a text-to-SQL tool.
- 🎓 GraphRAG and knowledge graphs: concepts and when they help.

### Section 13: Multi-user and multi-tenant design
- 🎓 Authentication (JWT/API keys) and document-level access control.
- 🛠️ Per-user/tenant metadata filters, so a user never retrieves another tenant's chunks.
- 🏷️ Tag `v0.4`: a feature-complete product.

---

## Part 5: Making it production-ready

### Section 14: Evaluation, measuring before you optimize
- 🎓 Retrieval metrics (recall@k, MRR) and generation metrics (faithfulness, answer relevance).
- 🛠️ Build a golden dataset, including synthetic Q&A generation.
- 🛠️ RAGAS and LLM-as-judge scripts in `evals/`.
- 🛠️ Run evals in CI: block a merge if quality drops.

### Section 15: Testing AI systems
- 🛠️ Unit tests that use fake LLM/embedding providers (the payoff of the base classes).
- 🛠️ Integration tests with a real vector DB in Docker.
- 🎓 Testing non-deterministic outputs.

### Section 16: Guardrails and security
- 🎓 OWASP Top 10 for LLMs: prompt injection, data leakage, insecure output handling.
- 🛠️ An input guard (injection/topic checks) and an output guard (PII redaction, grounding check) in `guardrails/`.
- 🛠️ Treat retrieved documents as untrusted (indirect prompt injection).

### Section 17: Performance and cost optimization
- 🎓 Where the latency goes: embedding, retrieval, reranking, generation.
- 🛠️ A semantic cache (`cache/`) and an exact-match cache.
- 🛠️ Async everywhere, plus batching embeddings.
- 🛠️ Model routing: a cheap model for easy queries and a strong model for hard ones. Token budgeting.
- 🛠️ Cost tracking per request and per user.

### Section 18: Observability
- 🎓 Logs vs metrics vs traces, and why LLM apps need tracing.
- 🛠️ Structured logging and request IDs.
- 🛠️ Tracing with Langfuse/LangSmith or OpenTelemetry: see every retrieval and prompt.
- 🛠️ Metrics dashboards (Prometheus + Grafana): latency p95, tokens, cost, error rate.
- 🛠️ A user-feedback (👍/👎) loop stored for later evals.

### Section 19: Scalable ingestion with background workers
- 🎓 Why uploads shouldn't block the API, and how queues work.
- 🛠️ Celery/RQ + Redis workers in `workers/`, with job status tracking.
- 🛠️ Incremental updates, deletes and re-indexing strategies.

### Section 20: Reliability and resilience
- 🛠️ Retries with backoff, timeouts and circuit breakers.
- 🛠️ Fallback LLM providers (provider A is down → switch to provider B).
- 🛠️ Rate limiting per user, plus graceful degradation.

### Section 21: Containerization and deployment
- 🛠️ Dockerfiles (multi-stage) and `docker-compose` for the API, worker, Qdrant, Redis, Postgres and UI.
- 🛠️ CI/CD with GitHub Actions: lint → test → eval → build → deploy.
- 🛠️ Deploy to the cloud (AWS ECS or GCP Cloud Run), with secrets management.
- 🎓 Kubernetes and autoscaling concepts. Self-hosted vs API models (vLLM, GPUs).
- 🏷️ Tag `v1.0`: production-ready DocuMind 🚀

---

## Part 6: System design mastery

### Section 22: System design case studies and interview prep
- 🎓 A framework for answering an AI system design question: requirements → estimates → architecture → deep dives → trade-offs.
- 🎓 Case studies: enterprise search assistant, customer-support bot, coding assistant, a RAG serving 10M documents.
- 🎓 Capacity estimation: QPS, tokens/day, storage for vectors, cost per month.

### Section 23: Capstone and what's next
- 🛠️ Capstone: extend DocuMind with one new feature, then evaluate and deploy it.
- 🎓 Next steps: fine-tuning embeddings, MCP servers, multi-agent systems.

---

## How the project grows

| Version | Sections | What you have |
|---|---|---|
| v0.1 | 1–3 | A modular CLI RAG chatbot |
| v0.2 | 4–7 | High-quality retrieval and cited answers |
| v0.3 | 8–10 | API, UI and memory |
| v0.4 | 11–13 | Agentic, multi-source, multi-tenant |
| v1.0 | 14–21 | Tested, evaluated, secured, observable and deployed |
