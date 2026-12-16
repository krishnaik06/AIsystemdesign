"""
The API's contract: every request body and every response, as Pydantic models.

FastAPI uses these models three ways:

    1. Validate what comes in: a bad request never reaches our code. FastAPI answers
       422 with the reason (see errors.py for the shape of that answer).
    2. Shape what goes out: response_model drops anything not declared here, so an
       internal field can't leak by accident.
    3. Document it: the OpenAPI page at /docs is generated from these classes.

Changing a field here changes the contract. Clients (the UI in Section 7, scripts,
other teams) depend on it, so add fields freely but rename or remove them with care.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import Orchestration, QueryTransform, RerankerName, RetrievalMode


# ---------------------------------------------------------------
# POST /chat and POST /chat/stream
# ---------------------------------------------------------------
class Message(BaseModel):
    """One earlier turn of the conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class Filters(BaseModel):
    """Search only part of the knowledge base (Section 3). Empty = search everything."""

    # Section 11: an unknown key is an error (422), not silently dropped. A client sending
    # {"tenant": ...} learns at once that the server sets the scope, not the request.
    model_config = ConfigDict(extra="forbid")

    source: list[str] | None = Field(None, examples=[["northwind_employee_handbook.md"]])
    file_type: list[str] | None = Field(None, examples=[["md"]])
    # Section 10: only tables, only image descriptions, or only plain text
    content_type: list[Literal["text", "table", "image"]] | None = Field(
        None, examples=[["table"]])

    def as_dict(self) -> dict:
        """The neutral filter dict the graph understands (app/retrieval/filters.py)."""
        return {key: value for key, value in self.model_dump().items() if value}


class ChatOptions(BaseModel):
    """
    Section 7: retrieval settings for ONE request, so the UI can compare techniques live.
    Leave a field out to use the server's setting. The allowed values are in GET /info.
    """

    retrieval_mode: RetrievalMode | None = None
    reranker: RerankerName | None = None
    query_transform: QueryTransform | None = None
    parent_context: bool | None = None
    rag_prompt_version: str | None = Field(None, examples=["latest"])
    # Section 9: who decides the steps, and corrective RAG on or off
    orchestration: Orchestration | None = None
    grade_documents: bool | None = None

    def overrides(self) -> dict:
        """Only the fields the client set: {"reranker": "none"}."""
        return {key: value for key, value in self.model_dump().items() if value is not None}


class ChatRequest(BaseModel):
    """
    Two ways to have a conversation:

    - session_id (Section 8): the server keeps the conversation. Create one with
      POST /sessions, then send only the new message each time.
    - history (Section 6): the client sends the conversation so far with every message,
      and the server remembers nothing.
    """

    # The body /docs pre-fills under "Try it out". Without it, Swagger builds one from
    # every field's example, filters included, and those filters match nothing:
    # every question would come back "I don't know".
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"message": "How many days of PTO?"}]}
    )

    message: str = Field(min_length=1, max_length=4_000, examples=["How many days of PTO?"])
    session_id: str | None = Field(
        None, description="Continue this stored conversation (POST /sessions). "
                          "Leave history empty: the server has it.")
    history: list[Message] = Field(default_factory=list, max_length=50)
    filters: Filters | None = None
    options: ChatOptions | None = None


class CitationOut(BaseModel):
    passage: int = Field(description="Which source the quote comes from: sources[passage-1]")
    source: str = Field(examples=["northwind_employee_handbook.md — Leave > Annual leave"])
    quote: str
    verified: bool | None = Field(description="True: the quote is in the passage. "
                                              "False: it is not. None: no quote given")


class SourceOut(BaseModel):
    """One passage the answer was written from."""

    number: int = Field(description="The [n] used in the answer and in citations")
    source: str = Field(examples=["northwind_employee_handbook.md"])
    label: str = Field(examples=["northwind_employee_handbook.md — Leave > Annual leave"])
    section: str | None = None
    page: int | None = Field(None, description="1-based page number (PDF)")
    text: str = Field("", description="The passage itself, as the LLM saw it")
    relevance: float | None = Field(None, description="The reranker's score, if it ran")
    origin: Literal["documents", "web", "database"] = Field(
        "documents", description="Section 9: where the passage came from")
    url: str | None = Field(None, description="Web pages: the page's address")
    content_type: Literal["text", "table", "image"] = Field(
        "text", description="Section 10: a passage of text, a table, or an image's description")
    image: str | None = Field(None, description="Images: the file name. Fetch the picture "
                                                "from GET /images/{image}")
    suspicious: str | None = Field(None, description="Section 14: why the ingestion scan "
                                   "flagged this passage (instructions aimed at an AI)")


class StepOut(BaseModel):
    node: str
    ms: float


class UsageOut(BaseModel):
    """Section 15: what this answer cost, and where the time went."""

    latency_ms: float = Field(description="The whole graph, start to end")
    model_calls: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int = Field(0, description="Input tokens billed at OpenAI's cached price")
    cost_usd: float = Field(description="From the price table (app/usage/prices.py); the "
                                        "embedding of the question is not counted")
    models: dict[str, float] = Field({}, description="Cost per model")
    steps: list[StepOut] = Field([], description="Each node's time, in the order they ended")


class ChatResponse(BaseModel):
    answer: str
    route: Literal["chat", "documents", "database", "web", "agent", "blocked"] = Field(
        description="chat: answered directly · documents / database / web: where the "
                    "router looked · agent: the agent chose its tools (Section 9) · "
                    "blocked: the input guard refused the message (Section 14)")
    answerable: bool = Field(description="False: the documents don't contain the answer")
    citations: list[CitationOut] = []
    sources: list[SourceOut] = []
    queries: list[str] = Field([], description="What was searched for, after the transform")
    actions: list[str] = Field([], description="Section 9: what the graph did, step by step",
                               examples=[["route → documents", "grade → 0 of 4 passages "
                                          "relevant", "retry → new query \"...\""]])
    sql: str | None = Field(None, description="The SQL query run on the company database")
    session_id: str | None = Field(None, description="The conversation this turn was saved to")
    # Section 14: guardrails
    warnings: list[str] = Field([], description="What the output guard took out, and "
                                "grounding problems (numbers not in the passages...)")
    blocked: Literal["injection", "harmful", "private_data", "policy"] | None = Field(
        None, description="Why the input guard refused the message (route = blocked)")
    # Section 15: performance and cost
    cached: Literal["exact", "semantic"] | None = Field(
        None, description="Answered from the cache: the same question (exact) or one with "
                          "the same meaning (semantic)")
    model: str | None = Field(None, description="The model that wrote the answer "
                                                "(MODEL_ROUTING may pick the strong one)")
    usage: UsageOut | None = None
    request_id: str | None = Field(None, description="Section 16: this answer's id. Send it "
                                   "to POST /feedback with a 👍 or 👎; it is also in the logs "
                                   "and the trace")


class UsageTotals(BaseModel):
    requests: int
    cached: int = Field(description="Of which answered from the cache")
    input_tokens: int
    output_tokens: int
    cost_usd: float
    avg_latency_ms: float


class UsageReport(BaseModel):
    """GET /usage (Section 15): what a user spent, today and since a date."""

    since: str = Field(description="UTC date the totals start from")
    today: UsageTotals = Field(description="This user, today (UTC)")
    total: UsageTotals = Field(description="This user, since `since`")
    daily_budget_usd: float | None = Field(
        None, description="USER_DAILY_BUDGET_USD: past it, /chat answers 429 until tomorrow")
    users: dict[str, UsageTotals] | None = Field(
        None, description="Admins only: every user of the tenant, biggest spender first")


class FeedbackIn(BaseModel):
    """POST /feedback (Section 16): a 👍 or 👎 on one of your answers."""

    request_id: str = Field(min_length=1, max_length=64, description="From ChatResponse")
    score: Literal["up", "down"]
    comment: str = Field("", max_length=1000, description="What was wrong (or right)")


class FeedbackOut(BaseModel):
    request_id: str
    score: Literal["up", "down"]
    langsmith: bool = Field(description="Also attached to the answer's trace in LangSmith")


# ---------------------------------------------------------------
# /sessions: conversations kept on the server (Section 8)
# ---------------------------------------------------------------
class NewSession(BaseModel):
    title: str = Field("", max_length=200,
                       description="Optional: untitled sessions take their first question")


class SessionOut(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class SessionList(BaseModel):
    sessions: list[SessionOut] = Field(description="Most recently used first")


class StoredMessageOut(Message):
    created_at: str


class MemoryOut(BaseModel):
    """What the LLM will see of this conversation with the next question."""

    summary: str = Field(description="The older messages, summarized ('' until needed)")
    summarized: int = Field(description="How many of the first messages the summary covers")
    window: list[Message] = Field(description="The latest messages sent word for word")
    window_tokens: int = Field(description="Estimated tokens of summary + window")
    max_tokens: int = Field(description="The budget: HISTORY_MAX_TOKENS")
    summarize_after: int
    keep_recent: int


class SessionDetail(SessionOut):
    messages: list[StoredMessageOut] = Field(description="The full conversation, in order")
    memory: MemoryOut


# ---------------------------------------------------------------
# POST /documents and GET /documents
# ---------------------------------------------------------------
JobStatus = Literal["queued", "running", "done", "failed"]


class FileResult(BaseModel):
    name: str
    chunks: int | None = None  # set once the file is ingested
    error: str | None = None
    # Section 17: each file is its own task (a worker each, with Redis)
    status: JobStatus = "queued"
    action: Literal["added", "updated", "unchanged"] | None = Field(
        None, description="added · updated (new chunks stored, stale ones deleted) · "
                          "unchanged (same bytes and settings: skipped, no model call)")
    added: int | None = Field(None, description="Chunks embedded and stored this time")
    removed: int | None = Field(None, description="Old chunks deleted")
    seconds: float | None = None


class Job(BaseModel):
    """An ingestion job: upload returns at once, then the client polls GET /jobs/{id}."""

    id: str
    status: JobStatus
    files: list[FileResult]
    chunks: int = Field(0, description="Chunks stored so far, all files together")
    kind: Literal["ingest", "reindex"] = "ingest"  # Section 17


class DocumentInfo(BaseModel):
    source: str
    chunks: int
    group: str | None = Field(None, description="Section 11: who in the tenant may read it")


class DocumentList(BaseModel):
    documents: list[DocumentInfo]
    total_chunks: int


# ---------------------------------------------------------------
# GET /info: what this server runs (Section 7: the UI builds its menus from it)
# ---------------------------------------------------------------
class PromptInfo(BaseModel):
    version: str = Field(examples=["v2"])
    description: str
    system: str
    human: str


class GraphEdge(BaseModel):
    source: str
    target: str
    conditional: bool = Field(description="True: the router picks this edge or another")


class GraphInfo(BaseModel):
    nodes: list[str] = Field(examples=[["__start__", "route", "chat", "__end__"]])
    edges: list[GraphEdge]


class ServerInfo(BaseModel):
    """Everything a client needs to draw its settings menus and explain the setup."""

    version: str
    settings: dict[str, str] = Field(description="The server's settings, for display")
    defaults: ChatOptions = Field(description="What a request gets if it sets no options")
    choices: dict[str, list[str]] = Field(description="The allowed values of each option")
    prompts: list[PromptInfo] = Field(description="Every rag_answer version, oldest first")
    graph: GraphInfo
    supported_types: list[str] = Field(examples=[[".md", ".pdf"]])
    max_upload_mb: int
    api_key_required: bool
    auth: Literal["off", "on"] = Field("off", description="Section 11: users and tenants")


# ---------------------------------------------------------------
# Section 11: who is signed in
# ---------------------------------------------------------------
class UserOut(BaseModel):
    id: str = Field(examples=["northwind:alice"])
    tenant: str = Field(examples=["northwind"])
    name: str = Field(examples=["alice"])
    role: Literal["admin", "member"]
    groups: list[str] = Field(description="The document groups they may read",
                              examples=[["everyone", "hr"]])
    database: bool = Field(description="Whether their questions may use the database route")


class TokenOut(BaseModel):
    """POST /auth/token: send it as `Authorization: Bearer <access_token>`."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int = Field(description="Seconds until it expires: then ask for a new one")
    user: UserOut


# ---------------------------------------------------------------
# GET /health and GET /health/ready
# ---------------------------------------------------------------
class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    auth: Literal["off", "on"] = Field("off", description="Section 11: on = sign in first")


class Readiness(BaseModel):
    status: Literal["ready", "not ready"]
    checks: dict[str, str] = Field(examples=[{"vector_store": "ok"}])


# ---------------------------------------------------------------
# Every error, from every endpoint, has this one shape
# ---------------------------------------------------------------
class ErrorDetail(BaseModel):
    code: str = Field(examples=["unsupported_file_type"])
    message: str
    request_id: str | None = None
    details: list[dict] | None = None  # validation errors: which field, and what's wrong


class ErrorResponse(BaseModel):
    error: ErrorDetail
