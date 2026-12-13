"""
Services: what the API DOES, with no HTTP in sight.

    routes  ──receive──►  services  ──receive──►  providers
    (HTTP: parse,          (the work: run the       (OpenAI, embeddings,
     validate, respond)     graph, ingest files)     the vector store)

A route never builds an LLM or opens a database: it is handed a service (deps.py).
A service never builds its providers: it is handed them here, in build_services().
That is dependency injection, and it is why the tests can run the whole API with a
fake LLM and an in-memory vector store: they hand in different providers.
"""

import logging
import threading
import uuid
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.vectorstores import VectorStore

from app.api.errors import ApiError
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    DocumentInfo,
    DocumentList,
    FileResult,
    Job,
    SourceOut,
)
from app.config import ROOT, Settings
from app.generation.streaming import stream_graph
from app.graph.builder import graph_from_store
from app.ingestion.loaders import SUPPORTED
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import ingest
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import count_chunks, get_vector_store, stored_metadatas

log = logging.getLogger("documind.api")
MISSING_KEY = "OPENAI_API_KEY is not set: copy .env.example to .env and add your key."


# ---------------------------------------------------------------
# Chat
# ---------------------------------------------------------------
class ChatService:
    """Answer one message: all at once (answer) or piece by piece (stream)."""

    def __init__(self, graph):
        self.graph = graph  # built once at startup, shared by every request

    @staticmethod
    def initial_state(request: ChatRequest) -> dict:
        roles = {"user": HumanMessage, "assistant": AIMessage}
        state = {"question": request.message,
                 "history": [roles[m.role](m.content) for m in request.history]}
        if request.filters and request.filters.as_dict():
            state["filters"] = request.filters.as_dict()
        return state

    @staticmethod
    def to_response(result: dict) -> ChatResponse:
        """The graph's final state → the public ChatResponse (only what clients need)."""
        sources = []
        for number, doc in enumerate(result.get("documents") or [], start=1):
            meta, page = doc.metadata, doc.metadata.get("page")
            sources.append(SourceOut(
                number=number, source=str(meta.get("source", "unknown")),
                label=source_label(meta), section=meta.get("section"),
                page=page + 1 if isinstance(page, int) else None))
        return ChatResponse(
            answer=result.get("answer", ""),
            route=result.get("route", "documents"),
            answerable=result.get("answerable", True),
            citations=[CitationOut(**c) for c in result.get("citations") or []],
            sources=sources,
        )

    def answer(self, request: ChatRequest) -> ChatResponse:
        return self.to_response(self.graph.invoke(self.initial_state(request)))

    def stream(self, request: ChatRequest) -> Iterator[tuple[str, dict]]:
        """(event name, data) pairs: step… token… done. routes/chat.py sends them as SSE."""
        shown = ""
        for event in stream_graph(self.graph, self.initial_state(request)):
            if event.kind == "step":
                yield "step", {"node": event.node}
            elif event.kind == "text" and event.data.startswith(shown):
                yield "token", {"text": event.data[len(shown):]}  # only the new characters
                shown = event.data
            elif event.kind == "done":
                yield "done", self.to_response(event.data).model_dump()


# ---------------------------------------------------------------
# Documents
# ---------------------------------------------------------------
class DocumentService:
    """Accept uploads, ingest them in the background, and report progress."""

    def __init__(self, vector_store: VectorStore, settings: Settings,
                 llm: BaseChatModel | None = None):
        self.vector_store, self.settings, self.llm = vector_store, settings, llm
        self.upload_dir = ROOT / settings.upload_dir
        self.max_bytes = settings.max_upload_mb * 1024 * 1024
        # Jobs live in memory: lost on restart, and not shared between several server
        # processes. Fine for one server; production keeps them in Redis or a database.
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()  # the background thread and requests share self.jobs

    def check(self, filename: str | None, size: int) -> str:
        """Validate one upload; return the safe file name to store it under."""
        # Path(...).name drops any folders: "../../app/config.py" becomes "config.py",
        # so an upload can never be written outside upload_dir.
        name = Path(filename or "").name
        if not name:
            raise ApiError(400, "missing_file_name", "Every uploaded file needs a name.")
        if Path(name).suffix.lower() not in SUPPORTED:
            raise ApiError(415, "unsupported_file_type",
                           f"{name}: supported types are {', '.join(sorted(SUPPORTED))}.")
        if size == 0:
            raise ApiError(400, "empty_file", f"{name} is empty.")
        if size > self.max_bytes:
            raise ApiError(413, "file_too_large",
                           f"{name} is over the {self.settings.max_upload_mb} MB limit.")
        return name

    def save(self, name: str, content: bytes) -> Path:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        path = self.upload_dir / name
        path.write_bytes(content)  # same name again = replace (and re-ingest) the file
        return path

    def create_job(self, names: list[str]) -> Job:
        job = Job(id=uuid.uuid4().hex, status="queued",
                  files=[FileResult(name=name) for name in names])
        with self._lock:
            self.jobs[job.id] = job
        return job

    def run_job(self, job_id: str, paths: list[Path]) -> None:
        """Ingest each file. Runs after the response is sent (a FastAPI background task)."""
        job = self.jobs[job_id]
        job.status = "running"
        for result, path in zip(job.files, paths, strict=True):
            try:
                result.chunks = ingest(path, self.vector_store, self.settings, self.llm)
                job.chunks += result.chunks
            except Exception:  # one bad file must not stop the others
                log.exception("ingesting %s failed (job %s)", path.name, job_id)
                result.error = "Could not read or store this file."
        job.status = "failed" if all(f.error for f in job.files) else "done"

    def get_job(self, job_id: str) -> Job:
        with self._lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise ApiError(404, "job_not_found", f"No ingestion job with id {job_id}.")
        return job

    def list_documents(self) -> DocumentList:
        counts = Counter(m.get("source", "unknown") for m in stored_metadatas(self.vector_store))
        return DocumentList(
            documents=[DocumentInfo(source=s, chunks=n) for s, n in sorted(counts.items())],
            total_chunks=sum(counts.values()))

    def count(self) -> int:
        return count_chunks(self.vector_store)


# ---------------------------------------------------------------
# Wiring: providers → services, once, at startup
# ---------------------------------------------------------------
@dataclass
class Services:
    settings: Settings
    chat: ChatService
    documents: DocumentService


def build_services(settings: Settings, llm: BaseChatModel | None = None,
                   vector_store: VectorStore | None = None) -> Services:
    """Create the providers (unless given: tests pass fakes), then the services."""
    if llm is None and settings.openai_api_key is None:
        # Fail at startup with a clear message, not at the first question with a traceback
        raise RuntimeError(MISSING_KEY)
    llm = llm or get_llm(settings)
    if vector_store is None:
        vector_store = get_vector_store(settings, get_embeddings(settings))
    return Services(
        settings=settings,
        chat=ChatService(graph_from_store(vector_store, llm, settings)),
        documents=DocumentService(vector_store, settings, llm),
    )
