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

from app.config import QueryTransform, RerankerName, RetrievalMode


# ---------------------------------------------------------------
# POST /chat and POST /chat/stream
# ---------------------------------------------------------------
class Message(BaseModel):
    """One earlier turn of the conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class Filters(BaseModel):
    """Search only part of the knowledge base (Section 3). Empty = search everything."""

    source: list[str] | None = Field(None, examples=[["northwind_employee_handbook.md"]])
    file_type: list[str] | None = Field(None, examples=[["md"]])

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

    def overrides(self) -> dict:
        """Only the fields the client set: {"reranker": "none"}."""
        return {key: value for key, value in self.model_dump().items() if value is not None}


class ChatRequest(BaseModel):
    """
    The API is stateless: the client sends the conversation so far with every message.
    (Section 8 stores conversations on the server instead.)
    """

    # The body /docs pre-fills under "Try it out". Without it, Swagger builds one from
    # every field's example, filters included, and those filters match nothing:
    # every question would come back "I don't know".
    model_config = ConfigDict(
        json_schema_extra={"examples": [{"message": "How many days of PTO?"}]}
    )

    message: str = Field(min_length=1, max_length=4_000, examples=["How many days of PTO?"])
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


class ChatResponse(BaseModel):
    answer: str
    route: Literal["chat", "documents"] = Field(
        description="chat: small talk or a general question · documents: searched the docs")
    answerable: bool = Field(description="False: the documents don't contain the answer")
    citations: list[CitationOut] = []
    sources: list[SourceOut] = []
    queries: list[str] = Field([], description="What was searched for, after the transform")


# ---------------------------------------------------------------
# POST /documents and GET /documents
# ---------------------------------------------------------------
JobStatus = Literal["queued", "running", "done", "failed"]


class FileResult(BaseModel):
    name: str
    chunks: int | None = None  # set once the file is ingested
    error: str | None = None


class Job(BaseModel):
    """An ingestion job: upload returns at once, then the client polls GET /jobs/{id}."""

    id: str
    status: JobStatus
    files: list[FileResult]
    chunks: int = Field(0, description="Chunks stored so far, all files together")


class DocumentInfo(BaseModel):
    source: str
    chunks: int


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


# ---------------------------------------------------------------
# GET /health and GET /health/ready
# ---------------------------------------------------------------
class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str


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
