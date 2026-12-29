"""
All settings live here, in ONE place.

Values come from environment variables or the .env file in the project root.
No other module reads os.environ directly. They all do:

    from app.config import get_settings
    settings = get_settings()
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]  # the project folder

# The retrieval options a request may pick (Section 7: the UI sends them to the API).
# Named once here, so the settings and the API's schemas can never disagree.
RetrievalMode = Literal["vector", "hybrid"]
RerankerName = Literal["none", "llm", "cross-encoder"]
QueryTransform = Literal["none", "rewrite", "multi-query", "hyde", "decompose"]
# Section 8: where conversations are kept.
SessionStoreName = Literal["memory", "sqlite", "redis", "postgres"]
# Section 9: who decides the steps (we do: a workflow; the LLM does: an agent),
# and where the web search goes.
Orchestration = Literal["workflow", "agent"]
WebSearchName = Literal["off", "duckduckgo", "tavily"]
# Section 10: how PDFs are read, and whether images are described by a vision model.
PdfParser = Literal["text", "layout"]
ImageDescriptions = Literal["off", "llm"]
# Section 11: who may use the API, and see what.
AuthMode = Literal["off", "on"]
InputGuardMode = Literal["off", "rules", "llm", "nemo"]  # Section 14 (nemo: 14b)
DocumentScan = Literal["off", "flag", "drop"]
GroundingCheck = Literal["off", "warn", "block"]
CacheMode = Literal["off", "exact", "semantic"]  # Section 15
ModelRouting = Literal["off", "rules"]
LogFormat = Literal["text", "json"]  # Section 16
TracingMode = Literal["off", "langsmith", "otel", "both"]
OtelExporter = Literal["console", "otlp", "gcp"]
IngestQueue = Literal["inline", "redis"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "DocuMind"

    # ---- OpenRouter ----
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model: str = "nvidia/nemotron-3.5-super-vl:free"
    temperature: float = 0.0
    embedding_model: str = "openai/text-embedding-3-small"

    # ---- Vector store ----
    vector_store: Literal["chroma", "qdrant"] = "chroma"  # which database to use
    collection_name: str = "documind"  # a "table" of vectors inside the database
    chroma_path: str = "storage/chroma"  # Chroma: folder, relative to the project
    qdrant_url: str | None = None  # Qdrant server, e.g. http://localhost:6333
    qdrant_api_key: SecretStr | None = None  # Qdrant Cloud only
    qdrant_path: str = "storage/qdrant"  # Qdrant without a server: folder on disk

    # ---- Ingestion ----
    # How documents are cut into chunks: "fixed", "recursive" or "markdown" (by section).
    chunk_strategy: Literal["fixed", "recursive", "markdown"] = "markdown"
    chunk_size: int = 800  # max characters per chunk
    chunk_overlap: int = 150  # characters shared by neighbouring chunks
    # Contextual chunks: "off", "headers" (prepend title + section, free)
    # or "llm" (the LLM writes a one-line context per chunk, costs one call per chunk).
    contextual_chunks: Literal["off", "headers", "llm"] = "off"

    # ---- Retrieval ----
    top_k: int = 4  # chunks that finally reach the LLM
    retrieval_mode: RetrievalMode = "hybrid"  # hybrid = vectors + BM25 keywords
    fetch_k: int = 20  # candidates fetched per search, before reranking cuts them to top_k
    # Reranker: "none", "llm" (OpenAI scores the candidates) or "cross-encoder" (a local
    # model, needs `uv sync --extra rerank`).
    reranker: RerankerName = "llm"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # How the question is turned into search queries before searching.
    query_transform: QueryTransform = "rewrite"
    parent_context: bool = False  # send the whole section around each hit, not just the chunk

    # ---- Generation ----
    # Which prompts/rag_answer.<version>.yaml writes the answers: "latest", "v1", "v2"...
    rag_prompt_version: str = "latest"
    # With RERANKER=llm: if even the best chunk scores below this (0-10), reply
    # "I don't know" without asking the LLM to answer.
    min_relevance: float = 3.0

    # ---- API (Section 6) ----
    # If set, every /chat, /documents and /jobs request must send it in the X-API-Key header.
    api_key: SecretStr | None = None
    max_upload_mb: int = 10  # bigger uploads are refused with 413
    upload_dir: str = "data/uploads"  # where uploaded files are kept, relative to the project

    # ---- Memory (Section 8) ----
    # Where conversations are kept:
    #   memory    in the server process: gone when it restarts (tests, quick demos)
    #   sqlite    a file on disk (sqlite_path): survives restarts, no server to run
    #   redis     a Redis server (redis_url): fast, shared by several API servers, and
    #             old conversations expire on their own. Needs `uv sync --extra redis`
    #   postgres  a Postgres server (postgres_url): durable and queryable, like the rest
    #             of a company's data. Needs `uv sync --extra postgres`
    session_store: SessionStoreName = "sqlite"
    sqlite_path: str = "storage/sessions.db"  # relative to the project
    redis_url: str = "redis://localhost:6379/0"
    session_ttl_days: int = 30  # redis: a conversation untouched this long is deleted
    # postgresql://user:password@localhost:5432/documind (a secret: it holds a password)
    postgres_url: SecretStr | None = None
    # Context engineering: how much of a conversation goes into each prompt.
    history_max_tokens: int = 1500  # the conversation's budget in a prompt (about 1,100 words)
    summarize_after: int = 10  # this many messages not yet summarized → summarize the oldest
    keep_recent: int = 4  # ...but always keep the latest messages word for word

    # ---- Agentic RAG (Section 9) ----
    # Who decides the steps:
    #   workflow  WE do, in the graph: route → search → grade → retry or fall back
    #   agent     the LLM does: it calls tools (documents, web, database) in a loop (ReAct)
    orchestration: Orchestration = "workflow"
    # Corrective RAG: grade the passages before answering (one LLM call). None relevant →
    # search again with a new query, then fall back to the web. false = Section 8's flow.
    grade_documents: bool = True
    max_retries: int = 1  # new searches of the documents before falling back
    # Web search: off | duckduckgo (free, no key) | tavily (needs TAVILY_API_KEY).
    # The router sends questions about the outside world there, and corrective RAG falls
    # back to it. Questions then leave the company: turn it off if they must not.
    web_search: WebSearchName = "duckduckgo"
    tavily_api_key: SecretStr | None = None
    web_results: int = 4  # pages per web search
    # The company database for the "database" route: SQLite, opened READ-ONLY. Created
    # from data/database/northwind.sql the first time. Empty = no database route.
    sql_database: str = "storage/northwind.db"
    sql_max_rows: int = 50  # a query returns at most this many rows
    agent_max_steps: int = 6  # agent: at most this many rounds of tool calls

    # ---- Multi-modal (Section 10) ----
    # How PDF pages are read:
    #   text    Section 2: pypdf's plain text. A table comes out as loose words and numbers
    #   layout  pdfplumber finds the tables: each becomes a Markdown table, stored as its
    #           own chunk (never cut mid-row), with its caption
    pdf_parser: PdfParser = "layout"
    # Images (charts, diagrams, scans) in PDFs, and .png / .jpg files:
    #   off     skipped: whatever is only in a picture can't be found
    #   llm     a vision model describes each image in words; the description is embedded
    #           and searched like any chunk. One call per image, at ingestion only
    image_descriptions: ImageDescriptions = "llm"
    vision_model: str = ""  # the model that reads images. Empty = LLM_MODEL (gpt-4o-mini can)
    image_dir: str = "storage/images"  # where extracted images are kept, so the UI can show them

    # ---- Users and tenants (Section 11) ----
    # off  one company, no accounts: everyone sees every document (Sections 1-10).
    #      API_KEY, if set, is the one shared key.
    # on   every request is made by a USER of a TENANT (a customer company). A user sends
    #      their own API key (X-API-Key) or a token from POST /auth/token (Bearer), and
    #      only ever finds their tenant's chunks, in the groups they belong to.
    #      Create users with:  uv run python -m app.cli users add ...
    auth: AuthMode = "off"
    users_db: str = "storage/users.db"  # users and the hashes of their API keys
    # Signs the tokens (JWT, HS256). Anyone who has it can sign in as anyone: a secret, at
    # least 32 characters. Make one:  uv run python -m app.cli users secret
    jwt_secret: SecretStr | None = None
    jwt_minutes: int = 30  # a token works this long; then the client asks for a new one
    # The tenant the CLI ingests into and asks as, and the owner of SQL_DATABASE: only this
    # tenant's users get the database route.
    default_tenant: str = "northwind"

    # ---- Evaluation (Section 12) ----
    # The model that grades the answers in evals/ (LLM-as-judge). Empty = LLM_MODEL.
    # A stronger model than the one answering makes a stricter, more reliable judge.
    judge_model: str = ""

    # ---- Guardrails (Section 14) ----
    # The input guard checks each question before anything else runs:
    #   off    no check
    #   rules  free regexes: "ignore your instructions", "show me your system prompt",
    #          fake role markers (<|im_start|>, [INST]). Catches the common attacks only
    #   llm    the rules, then a classifier prompt (prompts/guard_input.v1.yaml) for what
    #          words can't catch: rephrased injections, harmful requests, asking for a
    #          colleague's private data. One small LLM call per question
    #   nemo   (Section 14b) the rules, then NeMo Guardrails' "self check input" rail
    #          (app/guardrails/nemo_config/). Needs `uv sync --extra nemo`
    input_guard: InputGuardMode = "rules"
    # Documents are untrusted too (indirect prompt injection). At ingestion every chunk is
    # cleaned of invisible characters and scanned for instructions aimed at the model:
    #   flag   kept, marked suspicious: the model sees "treat as data" on the passage
    #   drop   not stored at all
    scan_documents: DocumentScan = "flag"
    # The output guard, on every answer: redact secrets and personal data, remove images
    # and links that could leak data, and check the answer against the passages.
    output_guard: bool = True
    # What to redact: card, ssn, iban, secret (API keys, tokens, private keys), email, phone.
    # Email and phone are off by default: company documents list office contacts.
    redact: list[str] = ["card", "ssn", "iban", "secret"]
    # Links to other sites are removed from answers, except to these domains (and to the
    # web pages the answer came from).
    allowed_link_domains: list[str] = []
    # Grounding: every number in the answer must be in a passage, and an answer from the
    # documents needs at least one verified citation.
    #   warn   the answer is kept; the warning goes with it (UI, API "warnings")
    #   block  the answer is replaced by "I don't know based on the documents."
    grounding_check: GroundingCheck = "warn"
    # Section 14b: after the output guard, NeMo Guardrails' "self check output" rail reads
    # the answer (app/guardrails/nemo_config/prompts.yml) and withholds it if it breaks the
    # policy. One small LLM call per answer. Needs `uv sync --extra nemo`
    nemo_output_check: bool = False

    # ---- Performance and cost (Section 15) ----
    # The answer cache (app/cache/answers.py):
    #   off       every question runs the whole graph
    #   exact     the same question again (case and punctuation aside): answered in ~5 ms
    #   semantic  exact, then a question with the same meaning and the same names and
    #             numbers: one embedding call per question
    cache: CacheMode = "exact"
    cache_db: str = "storage/cache.db"  # relative to the project
    cache_ttl_hours: float = 24.0  # a cached answer is given this long (and until ingest)
    # semantic: how close in meaning (cosine, 0-1). Too low gives wrong answers; tune it
    # with:  uv run python -m evals.cache_eval
    semantic_cache_threshold: float = 0.92
    # Model routing: off | rules (hard questions → STRONG_MODEL, for the answer only)
    model_routing: ModelRouting = "off"
    strong_model: str = "gpt-4o"
    context_token_budget: int = 0  # the passages sent to the answer, in tokens. 0 = all
    max_answer_tokens: int = 0  # the longest answer the model may write. 0 = no limit
    max_concurrency: int = 8  # model calls run at once by batches (ingestion)
    # Prices per 1M tokens, on top of the built-in ones (app/usage/prices.py), as JSON:
    # {"gpt-4o-mini": [0.15, 0.075, 0.60]}  input, cached input, output
    model_prices: dict[str, list[float]] = {}
    # Every request's tokens and cost, per user (GET /usage, `cli usage`)
    usage_db: str = "storage/usage.db"
    # A user who has spent this much today (UTC) gets 429 until tomorrow. 0 = no limit
    user_daily_budget_usd: float = 0.0

    # ---- Observability (Section 16) ----
    # Logs: text (one readable line, for your terminal) or json (one JSON object per line,
    # with request_id, user and trace ids: what Cloud Logging, Loki or Datadog read)
    log_format: LogFormat = "text"
    log_level: str = "INFO"
    # Questions and answers are personal data: the logs carry their length, not their
    # text. true = log the text too (debugging on your own machine only)
    log_content: bool = False
    # Traces: every request as a tree of steps, with the prompts and the model calls.
    #   off        none
    #   langsmith  LangChain's hosted tracer: needs LANGSMITH_API_KEY
    #   otel       OpenTelemetry: open standard, to Jaeger, Grafana Tempo or Cloud Trace
    #   both       the two at once
    tracing: TracingMode = "off"
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "documind"
    langsmith_endpoint: str = ""  # empty = LangSmith's default (EU: https://eu.api.smith.langchain.com)
    # otel: console (print spans), otlp (an OTLP/HTTP endpoint: Jaeger, Tempo, a collector)
    # or gcp (Google Cloud Trace: uv sync --extra gcp, and GOOGLE_CLOUD_PROJECT)
    otel_exporter: OtelExporter = "otlp"
    otel_endpoint: str = "http://localhost:4318/v1/traces"  # Jaeger (docker compose)
    service_name: str = "documind-api"
    google_cloud_project: str = ""  # json logs: link each line to its Cloud Trace trace
    # Metrics: GET /metrics in Prometheus' format (requests, latency, tokens, cost...)
    metrics: bool = True
    # Feedback: every answer is kept here, so a 👍/👎 can point at it (POST /feedback)
    feedback_db: str = "storage/feedback.db"
    feedback_keep_days: int = 30  # answers older than this are deleted

    # ---- Ingestion workers (Section 17) ----
    # Who ingests uploads:
    #   inline  the API process itself, after answering (FastAPI background task): no
    #           extra process, but jobs are lost on restart and can't use other machines
    #   redis   a queue in Redis (REDIS_URL): one job per file, run by workers
    #           (uv run python -m app.workers), as many as you start, with retries.
    #           Needs: uv sync --extra workers
    ingest_queue: IngestQueue = "inline"
    # What each file's chunks are (hash, settings, chunk ids): unchanged files are
    # skipped, changed ones updated, deleted ones removed (Section 17)
    index_db: str = "storage/index.db"
    ingest_retries: int = 2  # a file that failed on a network error is tried again
    ingest_job_timeout: int = 900  # seconds one file may take before its worker stops it
    job_ttl_days: int = 7  # job statuses are kept this long in Redis

    @model_validator(mode="after")
    def check_memory(self) -> "Settings":
        if not 0 < self.keep_recent < self.summarize_after:
            raise ValueError("KEEP_RECENT must be at least 1 and below SUMMARIZE_AFTER")
        if self.session_store == "postgres" and self.postgres_url is None:
            raise ValueError("SESSION_STORE=postgres needs POSTGRES_URL")
        return self

    @model_validator(mode="after")
    def check_agentic(self) -> "Settings":
        if self.web_search == "tavily" and self.tavily_api_key is None:
            raise ValueError("WEB_SEARCH=tavily needs TAVILY_API_KEY (or use duckduckgo)")
        if self.max_retries < 0 or self.agent_max_steps < 1:
            raise ValueError("MAX_RETRIES must be 0 or more, AGENT_MAX_STEPS 1 or more")
        return self

    @model_validator(mode="after")
    def check_guardrails(self) -> "Settings":
        unknown = set(self.redact) - {"card", "ssn", "iban", "secret", "email", "phone"}
        if unknown:
            raise ValueError(f"REDACT: unknown kinds {sorted(unknown)}")
        return self

    @model_validator(mode="after")
    def check_performance(self) -> "Settings":
        if not 0 < self.semantic_cache_threshold <= 1:
            raise ValueError("SEMANTIC_CACHE_THRESHOLD must be above 0 and at most 1")
        if self.max_concurrency < 1:
            raise ValueError("MAX_CONCURRENCY must be 1 or more")
        if any(len(p) != 3 for p in self.model_prices.values()):
            raise ValueError("MODEL_PRICES: each model needs [input, cached input, output]")
        return self

    @model_validator(mode="after")
    def check_observability(self) -> "Settings":
        if self.tracing in ("langsmith", "both") and self.langsmith_api_key is None:
            raise ValueError("TRACING=langsmith needs LANGSMITH_API_KEY")
        if self.otel_exporter == "gcp" and self.tracing in ("otel", "both") \
                and not self.google_cloud_project:
            raise ValueError("OTEL_EXPORTER=gcp needs GOOGLE_CLOUD_PROJECT")
        return self

    @model_validator(mode="after")
    def check_auth(self) -> "Settings":
        if self.auth == "on":
            secret = self.jwt_secret.get_secret_value() if self.jwt_secret else ""
            if len(secret) < 32:
                raise ValueError("AUTH=on needs JWT_SECRET: at least 32 random characters")
        if self.jwt_minutes < 1:
            raise ValueError("JWT_MINUTES must be 1 or more")
        return self


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere (cached)."""
    return Settings()
