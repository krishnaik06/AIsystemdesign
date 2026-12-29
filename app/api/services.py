"""
Services: what the API DOES, with no HTTP in sight.

    routes  ──receive──►  services  ──receive──►  providers
    (HTTP: parse,          (the work: run the       (OpenAI, embeddings,
     validate, respond)     graph, ingest files)     the vector store)

A route never builds an LLM or opens a database: it is handed a service (deps.py).
A service never builds its providers: it is handed them here, in build_services().
That is dependency injection, and it is why the tests can run the whole API with a
fake LLM and an in-memory vector store: they hand in different providers.

Section 11: every method that reads or changes data takes the USER (None = AUTH=off).
The rules of what a user may see are in app/auth/access.py; the services apply them.

Section 15: every answer is measured (a UsageTracker per request), written to the
ledger, and refused with 429 once its user has spent USER_DAILY_BUDGET_USD today.

Section 16: every answer gets a request_id, is traced (TRACING), logged as one "answer"
line, counted in the metrics, and kept so a 👍/👎 can be given on it (observer.py).
"""

import logging
import threading
import typing
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.vectorstores import VectorStore

from app.api.errors import ApiError
from app.api.schemas import (
    ChatOptions,
    ChatRequest,
    ChatResponse,
    CitationOut,
    DocumentInfo,
    DocumentList,
    GraphEdge,
    GraphInfo,
    Job,
    MemoryOut,
    Message,
    PromptInfo,
    ServerInfo,
    SessionDetail,
    SessionList,
    SessionOut,
    SourceOut,
    StepOut,
    StoredMessageOut,
    UsageOut,
    UsageReport,
    UsageTotals,
    UserOut,
)
from app.auth import User, UserStore, access_filter, allowed_routes, require_admin, scoped
from app.cache import AnswerCache
from app.config import ROOT, Orchestration, QueryTransform, RetrievalMode, Settings
from app.generation.prompts import load_prompt, versions
from app.generation.streaming import stream_graph
from app.graph.builder import get_cache, graph_from_store
from app.guardrails import OutputGuard
from app.ingestion.index import DocumentIndex, delete_file
from app.ingestion.loaders import SUPPORTED
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import image_folder
from app.memory import ConversationMemory, Session, SessionNotFound
from app.memory.context import count_tokens
from app.memory.store import InMemorySessionStore
from app.observability import Observability, logs, new_request_id
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import (
    clear_vector_store,
    count_chunks,
    delete_chunks,
    get_vector_store,
    stored_metadatas,
)
from app.retrieval.filters import python_filter
from app.retrieval.reranker import available_rerankers
from app.usage import Price, Usage, UsageLedger, UsageTracker, price_table
from app.usage.ledger import Totals, today
from app.workers import Ingestor, InlineQueue, MemoryJobStore

log = logging.getLogger("documind.api")
MISSING_KEY = "OPENROUTER_API_KEY is not set: copy .env.example to .env and add your key."


# ---------------------------------------------------------------
# Chat
# ---------------------------------------------------------------
class ChatService:
    """Answer one message: all at once (answer) or piece by piece (stream)."""

    def __init__(self, graph, make_graph: Callable[[dict], object] | None = None,
                 defaults: ChatOptions | None = None, memory: ConversationMemory | None = None,
                 database_tenant: str = "northwind",
                 preview: Callable[[str], str] | None = None,
                 ledger: UsageLedger | None = None, prices: dict[str, Price] | None = None,
                 daily_budget_usd: float = 0.0, observer: Observability | None = None):
        self.graph = graph  # built once at startup, shared by every request
        self.observer = observer or Observability.off()  # Section 16
        # Section 15: the cost of every answer, per user, and the daily limit
        self.ledger, self.prices, self.daily_budget_usd = ledger, prices, daily_budget_usd
        self.preview = preview  # Section 14: the output guard, on the streamed preview
        self.database_tenant = database_tenant  # Section 11: whose SQL_DATABASE it is
        # Section 8: stored conversations. (Default: kept in RAM, never summarized.)
        self.memory = memory or ConversationMemory(InMemorySessionStore())
        # Section 7: a request may pick other retrieval options (ChatOptions).
        # make_graph(overrides) builds a graph with them; each one is built once, kept,
        # and shared by every later request that picks the same options.
        self.make_graph, self.defaults = make_graph, defaults or ChatOptions()
        self._graphs: dict[tuple, object] = {}
        self._lock = threading.Lock()

    def graph_for(self, request: ChatRequest):
        """The default graph, or the one built for this request's options."""
        chosen = request.options.overrides() if request.options else {}
        default = self.defaults.overrides()
        overrides = {k: v for k, v in chosen.items() if v != default.get(k)}  # real changes
        if not overrides:
            return self.graph
        version = overrides.get("rag_prompt_version")
        if version is not None and version not in ("latest", *versions("rag_answer")):
            raise ApiError(422, "unknown_prompt_version",
                           f"No prompt version {version!r}. See GET /info for the choices.")
        if self.make_graph is None:
            raise ApiError(400, "options_not_supported",
                           "This server can't change retrieval options per request.")
        key = tuple(sorted(overrides.items()))
        with self._lock:  # two requests with new options at once: build only once
            if key not in self._graphs:
                try:
                    self._graphs[key] = self.make_graph(overrides)
                except RuntimeError as error:  # e.g. the cross-encoder extra isn't installed
                    raise ApiError(400, "option_unavailable", str(error)) from error
            return self._graphs[key]

    def history(self, request: ChatRequest, user: User | None = None) -> list:
        """The conversation so far: from the session (Section 8) or sent by the client."""
        if request.session_id is None:
            roles = {"user": HumanMessage, "assistant": AIMessage}
            return [roles[m.role](m.content) for m in request.history]
        if request.history:
            raise ApiError(422, "history_and_session",
                           "Send a session_id or a history, not both: the session has the "
                           "history.")
        return self.memory.history(self.session(request.session_id, user))

    def session(self, session_id: str, user: User | None = None) -> Session:
        return load_own_session(self.memory, session_id, user,
                                "create one with POST /sessions.")

    def initial_state(self, request: ChatRequest, user: User | None = None) -> dict:
        state = {"question": request.message, "history": self.history(request, user)}
        # Section 11: the user's filters + their scope (tenant, groups). AUTH=off: as is.
        filters = scoped(request.filters.as_dict() if request.filters else None, user)
        if filters:
            state["filters"] = filters
        routes = allowed_routes(user, self.database_tenant)
        if routes is not None:
            state["routes"] = routes
        return state

    @staticmethod
    def to_response(result: dict, usage: Usage | None = None) -> ChatResponse:
        """The graph's final state → the public ChatResponse (only what clients need)."""
        sources = []
        for number, doc in enumerate(result.get("documents") or [], start=1):
            meta, page = doc.metadata, doc.metadata.get("page")
            score = meta.get("rerank_score")  # set by the reranker (Section 4)
            origin = meta.get("origin", "documents")  # Section 9: or "web", "database"
            sources.append(SourceOut(
                number=number, source=str(meta.get("source", "unknown")),
                label=source_label(meta), section=meta.get("section"),
                page=page + 1 if isinstance(page, int) else None,
                text=doc.page_content, relevance=float(score) if score is not None else None,
                origin=origin, url=meta.get("source") if origin == "web" else None,
                content_type=meta.get("content_type", "text"),  # Section 10
                image=meta.get("image"), suspicious=meta.get("suspicious")))
        return ChatResponse(
            answer=result.get("answer", ""),
            route=result.get("route", "documents"),
            answerable=result.get("answerable", True),
            citations=[CitationOut(**c) for c in result.get("citations") or []],
            sources=sources,
            queries=result.get("queries") or [],
            actions=result.get("actions") or [],
            sql=result.get("sql") or None,
            warnings=result.get("warnings") or [],
            blocked=(result.get("guard") or {}).get("blocked"),
            cached=(result.get("cache") or {}).get("hit"),  # Section 15
            model=result.get("model"),
            usage=usage_out(usage) if usage is not None else None,
        )

    def remember(self, request: ChatRequest, response: ChatResponse) -> ChatResponse:
        """Save the finished turn to its session, if it has one."""
        if request.session_id:
            self.memory.remember(request.session_id, request.message, response.answer)
            response.session_id = request.session_id
        return response

    def compact(self, request: ChatRequest) -> None:
        """Summarize a long conversation. Runs AFTER the response is sent (a background
        task), so nobody waits for it. If it fails, the next turn simply tries again."""
        if request.session_id:
            try:
                self.memory.compact(request.session_id)
            except Exception:
                log.exception("summarizing session %s failed", request.session_id[:8])

    # ---- Section 15: the budget and the ledger ----
    def check_budget(self, user: User | None) -> None:
        """429 once this user has spent today's budget. Checked BEFORE any model call."""
        if self.ledger is None or self.daily_budget_usd <= 0:
            return
        if self.ledger.over_budget(owner_id(user), self.daily_budget_usd):
            raise ApiError(429, "budget_exceeded",
                           f"You have used today's budget (${self.daily_budget_usd:.2f}). "
                           "It resets at midnight UTC.")

    def run_config(self, request: ChatRequest, user: User | None,
                   tracker: UsageTracker) -> dict:
        """Section 16: the graph's config: the tracker, the tracers, and the ids."""
        logs.user_id.set(owner_id(user) or "-")  # this request's later log lines say who
        return self.observer.run(tracker, request_id=new_request_id(), user_id=owner_id(user),
                                 session_id=request.session_id or "")

    def measured(self, request: ChatRequest, result: dict, tracker: UsageTracker,
                 user: User | None, config: dict) -> ChatResponse:
        """The response, with what it cost (written to the ledger), logged and counted."""
        usage = tracker.summary(self.prices)
        response = self.to_response(result, usage)
        response.request_id = config["metadata"]["request_id"]
        tenant = user.tenant if user else ""
        if self.ledger is not None:
            self.ledger.record(usage, user_id=owner_id(user), tenant=tenant,
                               route=response.route, cache=response.cached or "")
        self.observer.answered(question=request.message, response=response, usage=usage,
                               config=config, user_id=owner_id(user), tenant=tenant)
        return response

    def answer(self, request: ChatRequest, user: User | None = None) -> ChatResponse:
        graph = self.graph_for(request)
        state = self.initial_state(request, user)
        self.check_budget(user)
        tracker = UsageTracker()  # Section 15: one per request
        config = self.run_config(request, user, tracker)
        result = graph.invoke(state, config=config)
        return self.remember(request, self.measured(request, result, tracker, user, config))

    def stream(self, request: ChatRequest,
               user: User | None = None) -> Iterator[tuple[str, dict]]:
        """(event name, data) pairs: step… token… done. routes/chat.py sends them as SSE."""
        # Not a generator itself: a bad option or an unknown session raises HERE, while
        # the route can still answer with a 4xx status. Inside the stream it could only be
        # an error event.
        graph, state = self.graph_for(request), self.initial_state(request, user)
        self.check_budget(user)  # over budget: a 429 status, not an error event
        return self._events(graph, request, state, user)

    def _events(self, graph, request: ChatRequest, state: dict,
                user: User | None = None) -> Iterator[tuple[str, dict]]:
        shown, tracker = "", UsageTracker()
        config = self.run_config(request, user, tracker)
        for event in stream_graph(graph, state, self.preview, config):
            if event.kind == "step":
                step = {"node": event.node}
                if event.node == "route":  # which way it went: the UI says what comes next
                    step["route"] = event.data.get("route")
                if event.data.get("actions"):  # Section 9: "grade → 0 of 4 relevant"...
                    step["actions"] = event.data["actions"]
                yield "step", step
            elif event.kind == "text" and event.data.startswith(shown):
                yield "token", {"text": event.data[len(shown):]}  # only the new characters
                shown = event.data
            elif event.kind == "done":
                # Saved only once the answer is complete: a failed turn isn't remembered
                response = self.remember(request, self.measured(request, event.data, tracker,
                                                                user, config))
                yield "done", response.model_dump()


def usage_out(usage: Usage) -> UsageOut:
    return UsageOut(latency_ms=round(usage.latency_ms, 1), model_calls=usage.calls,
                    input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                    cached_tokens=usage.cached_tokens, cost_usd=round(usage.cost_usd, 6),
                    models={m: round(c, 6) for m, c in usage.models.items()},
                    steps=[StepOut(node=s.node, ms=round(s.ms, 1)) for s in usage.steps])


def totals_out(totals: Totals) -> UsageTotals:
    return UsageTotals(requests=totals.requests, cached=totals.cached,
                       input_tokens=totals.input_tokens, output_tokens=totals.output_tokens,
                       cost_usd=round(totals.cost_usd, 6),
                       avg_latency_ms=round(totals.avg_latency_ms, 1))


def usage_report(ledger: UsageLedger, user: User | None, since: str,
                 budget_usd: float = 0.0) -> UsageReport:
    """GET /usage: your own spending. An admin (or AUTH=off) also sees every user's."""
    me = owner_id(user)
    report = UsageReport(since=since, today=totals_out(ledger.totals(me, since=today())),
                         total=totals_out(ledger.totals(me, since=since)),
                         daily_budget_usd=budget_usd or None)
    if user is None or user.role == "admin":
        tenant = user.tenant if user else None  # an admin sees only their own tenant
        report.users = {uid or "local": totals_out(t)
                        for uid, t in ledger.by_user(since, tenant).items()}
    return report


# ---------------------------------------------------------------
# Sessions (Section 8): the conversations ChatService remembers
# ---------------------------------------------------------------
def owner_id(user: User | None) -> str:
    return user.id if user else ""


def load_own_session(memory: ConversationMemory, session_id: str, user: User | None,
                     hint: str = "") -> Session:
    """The session, if it is this user's. Someone else's answers 404, exactly like one that
    doesn't exist: a 403 would confirm that the id is real."""
    try:
        session = memory.load(session_id)
    except SessionNotFound:
        session = None
    if session is None or (user is not None and session.owner != user.id):
        raise ApiError(404, "session_not_found", f"No session {session_id}" +
                       (f": {hint}" if hint else "."))
    return session


class SessionService:
    """Create, list, read and delete stored conversations. Shares ChatService's memory."""

    def __init__(self, memory: ConversationMemory):
        self.memory = memory

    def create(self, title: str = "", user: User | None = None) -> SessionOut:
        return self.out(self.memory.start(title, owner_id(user)))

    def list(self, limit: int, user: User | None = None) -> SessionList:
        owner = user.id if user else None  # AUTH=off: everyone's (there is one "everyone")
        return SessionList(sessions=[self.out(s)
                                     for s in self.memory.store.list(limit, owner=owner)])

    def get(self, session_id: str, user: User | None = None) -> SessionDetail:
        session = load_own_session(self.memory, session_id, user)
        window = self.memory.history(session)  # exactly what the next prompt gets
        roles = {"human": "user", "ai": "assistant"}
        return SessionDetail(
            **self.out(session).model_dump(),
            messages=[StoredMessageOut(role=m.role, content=m.content, created_at=m.created_at)
                      for m in session.messages],
            memory=MemoryOut(
                summary=session.summary, summarized=session.summarized,
                window=[Message(role=roles[m.type], content=m.content)
                        for m in window if m.type in roles],  # the summary is shown above
                window_tokens=count_tokens(window), max_tokens=self.memory.max_tokens,
                summarize_after=self.memory.summarize_after,
                keep_recent=self.memory.keep_recent))

    def delete(self, session_id: str, user: User | None = None) -> None:
        load_own_session(self.memory, session_id, user)  # 404 unless it's theirs
        if not self.memory.store.delete(session_id):
            raise ApiError(404, "session_not_found", f"No session {session_id}.")

    @staticmethod
    def out(session: Session) -> SessionOut:
        return SessionOut(id=session.id, title=session.title or "New conversation",
                          created_at=session.created_at, updated_at=session.updated_at)


# ---------------------------------------------------------------
# Documents
# ---------------------------------------------------------------
class DocumentService:
    """Accept uploads, hand them to the ingestion queue, and report progress.

    Section 17: each file is indexed incrementally (app/ingestion/index.py), by the API
    process (INGEST_QUEUE=inline) or by workers (redis). Job statuses live in the job
    store: this process's memory (inline) or Redis (shared with the workers)."""

    def __init__(self, vector_store: VectorStore, settings: Settings,
                 llm: BaseChatModel | None = None, cache: AnswerCache | None = None, *,
                 index: DocumentIndex | None = None, jobs=None, queue=None):
        self.vector_store, self.settings, self.llm = vector_store, settings, llm
        self.cache = cache  # Section 15: new or deleted documents → forget cached answers
        self.upload_dir = ROOT / settings.upload_dir
        self.max_bytes = settings.max_upload_mb * 1024 * 1024
        self.index = index or DocumentIndex.from_settings(settings)  # Section 17
        self.jobs = jobs or MemoryJobStore()
        self.queue = queue or InlineQueue(
            Ingestor(vector_store, settings, self.jobs, self.index, llm, cache))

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

    def tenant(self, user: User | None) -> str:
        return user.tenant if user else self.settings.default_tenant

    def check_upload(self, user: User | None, group: str) -> None:
        """Section 11: only a tenant's admins add documents, to a group they belong to."""
        require_admin(user)
        if user is not None and group not in user.can_read():
            raise ApiError(403, "forbidden", f"You are not in the group {group!r}: you "
                                             "could upload to it, but never read it back.")

    def save(self, name: str, content: bytes, user: User | None = None) -> Path:
        folder = self.upload_dir / self.tenant(user)  # Section 11: a folder per tenant
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_bytes(content)  # same name again = replace (and re-ingest) the file
        return path

    def create_job(self, names: list[str], user: User | None = None,
                   kind: str = "ingest") -> Job:
        return self.jobs.create(uuid.uuid4().hex, names, self.tenant(user), kind)

    def enqueue(self, job: Job, paths: list[Path], group: str = "everyone",
                user: User | None = None, force: bool = False, background=None) -> None:
        """Section 17: to the queue. inline: runs after the response (background)."""
        self.queue.submit(job.id, paths, self.tenant(user), group, force, background)

    def delete_document(self, source: str, user: User | None = None) -> int:
        """Section 17: one file's chunks out of the knowledge base (admins only)."""
        require_admin(user)
        tenant = self.tenant(user)
        if self.index.get(tenant, source) is None and not any(
                d.source == source for d in self.list_documents(user).documents):
            raise ApiError(404, "document_not_found", f"No document named {source}.")
        removed = delete_file(source, self.vector_store, self.index, tenant)
        self.forget_answers()
        return removed

    def reindex(self, user: User | None = None, everything: bool = False,
                background=None) -> Job | None:
        """Section 17: re-ingest the files chunked with other settings than today's
        (everything: all of them). None: nothing to do."""
        require_admin(user)
        tenant = self.tenant(user)
        records = (self.index.records(tenant) if everything
                   else self.index.stale(self.settings, tenant))
        records = [r for r in records if Path(r.path).is_file()]  # the file is still there
        if not records:
            return None
        job = self.create_job([r.source for r in records], user, kind="reindex")
        # one group per file: submit them one by one (the same job)
        for n, record in enumerate(records):
            self.queue.submit_one(job.id, n, Path(record.path), tenant, record.group,
                                  force=everything, background=background)
        return job

    def forget_answers(self) -> None:
        """Section 15: the documents changed, so any cached answer may be wrong now."""
        if self.cache is not None:
            self.cache.clear()

    def get_job(self, job_id: str, user: User | None = None) -> Job:
        found = self.jobs.get(job_id)
        if found is None or found[1] != self.tenant(user):  # another tenant's: not found
            raise ApiError(404, "job_not_found", f"No ingestion job with id {job_id}.")
        return found[0]

    def list_documents(self, user: User | None = None) -> DocumentList:
        """The files this user can search (AUTH=off: all of them), with their group."""
        metadatas = stored_metadatas(self.vector_store)
        if user is not None:
            visible = python_filter(access_filter(user))
            metadatas = [m for m in metadatas if visible(Document(page_content="", metadata=m))]
        counts = Counter((m.get("source", "unknown"), m.get("group")) for m in metadatas)
        return DocumentList(
            documents=[DocumentInfo(source=s, chunks=n, group=g)
                       for (s, g), n in sorted(counts.items(), key=lambda kv: str(kv[0]))],
            total_chunks=sum(counts.values()))

    def count(self) -> int:
        return count_chunks(self.vector_store)

    def clear(self, user: User | None = None) -> None:
        """Delete every chunk (AUTH=on: every chunk OF THE TENANT, admins only).
        (The uploaded files stay in upload_dir.)"""
        if user is None:
            clear_vector_store(self.vector_store)
            for record in self.index.records():  # Section 17: the index forgets them too
                self.index.remove(record.tenant, record.source)
        else:
            require_admin(user)
            delete_chunks(self.vector_store, {"tenant": user.tenant})
            self.index.remove(user.tenant)
        self.forget_answers()

    def image_path(self, name: str, user: User | None = None) -> Path:
        """Section 10: a picture taken from a document at ingestion (IMAGE_DIR).
        Section 11: only from the user's tenant's folder."""
        image_dir = image_folder(self.settings, self.tenant(user)).resolve()
        path = (image_dir / Path(name).name).resolve()  # .name: never outside image_dir
        if path.suffix.lower() != ".png" or not path.is_file() or path.parent != image_dir:
            raise ApiError(404, "image_not_found", f"No image named {name}.")
        return path


# ---------------------------------------------------------------
# Wiring: providers → services, once, at startup
# ---------------------------------------------------------------
@dataclass
class Services:
    settings: Settings
    chat: ChatService
    documents: DocumentService
    users: UserStore | None = None  # Section 11: AUTH=on only
    ledger: UsageLedger | None = None  # Section 15: what every request cost
    cache: AnswerCache | None = None  # Section 15: CACHE=exact or semantic
    observer: Observability | None = None  # Section 16: metrics, traces, feedback

    @property
    def sessions(self) -> SessionService:
        return SessionService(self.chat.memory)  # the same memory the chat uses


def build_services(settings: Settings, llm: BaseChatModel | None = None,
                   vector_store: VectorStore | None = None,
                   memory: ConversationMemory | None = None,
                   users: UserStore | None = None,
                   observer: Observability | None = None) -> Services:
    """Create the providers (unless given: tests pass fakes), then the services."""
    if llm is None and (
        settings.openrouter_api_key is None
        or not settings.openrouter_api_key.get_secret_value().strip()
    ):
        # Fail at startup with a clear message, not at the first question with a traceback
        raise RuntimeError(MISSING_KEY)
    llm = llm or get_llm(settings)
    if vector_store is None:
        vector_store = get_vector_store(settings, get_embeddings(settings))
    memory = memory or ConversationMemory.from_settings(settings, llm)  # SESSION_STORE
    cache = get_cache(settings, vector_store)  # Section 15: one, shared by every graph
    ledger = UsageLedger.from_settings(settings)
    observer = observer or Observability.from_settings(settings)  # Section 16

    def make_graph(overrides: dict):
        """The same store and LLM, other retrieval settings (a request's ChatOptions)."""
        return graph_from_store(vector_store, llm, settings.model_copy(update=overrides),
                                cache=cache)

    if users is None and settings.auth == "on":
        users = UserStore.from_settings(settings)  # USERS_DB

    return Services(
        settings=settings,
        chat=ChatService(graph_from_store(vector_store, llm, settings, cache=cache), make_graph,
                         defaults=default_options(settings), memory=memory,
                         database_tenant=settings.default_tenant,
                         preview=OutputGuard.from_settings(settings).preview
                         if settings.output_guard else None,
                         ledger=ledger, prices=price_table(settings.model_prices),
                         daily_budget_usd=settings.user_daily_budget_usd, observer=observer),
        documents=document_service(vector_store, settings, llm, cache),
        users=users,
        ledger=ledger,
        cache=cache,
        observer=observer,
    )


def document_service(vector_store: VectorStore, settings: Settings, llm: BaseChatModel,
                     cache: AnswerCache | None) -> DocumentService:
    """Section 17: INGEST_QUEUE=inline (this process) or redis (workers)."""
    if settings.ingest_queue == "inline":
        return DocumentService(vector_store, settings, llm, cache)
    try:
        from app.workers import RedisJobStore, RedisQueue
    except ImportError:
        raise RuntimeError("INGEST_QUEUE=redis needs: uv sync --extra workers") from None
    return DocumentService(vector_store, settings, llm, cache,
                           jobs=RedisJobStore.from_settings(settings),
                           queue=RedisQueue.from_settings(settings))


def default_options(settings: Settings) -> ChatOptions:
    return ChatOptions(**{name: getattr(settings, name) for name in ChatOptions.model_fields})


def session_store_label(s: Settings) -> str:
    """Where conversations are kept, for display: no passwords (postgres_url has one)."""
    where = {"memory": "in RAM: lost on restart", "sqlite": s.sqlite_path,
             "redis": f"{s.redis_url.split('@')[-1]} · TTL {s.session_ttl_days} days",
             "postgres": "server"}[s.session_store]
    return f"{s.session_store} ({where})"


def server_info(services: Services, version: str) -> ServerInfo:
    """GET /info: the settings, the choices, the prompts and the graph's shape."""
    s = services.settings
    where = s.qdrant_url if s.vector_store == "qdrant" and s.qdrant_url else "local folder"
    graph = services.chat.graph.get_graph()
    return ServerInfo(
        version=version,
        settings={
            "llm_model": s.llm_model, "embedding_model": s.embedding_model,
            "vector_store": f"{s.vector_store} ({where})", "collection": s.collection_name,
            "chunking": f"{s.chunk_strategy} · size {s.chunk_size} · overlap {s.chunk_overlap}",
            "contextual_chunks": s.contextual_chunks,
            "top_k": str(s.top_k), "fetch_k": str(s.fetch_k),
            "min_relevance": f"{s.min_relevance:g}", "upload_dir": s.upload_dir,
            "session_store": session_store_label(s),
            "memory": f"{s.history_max_tokens} tokens · summarize after {s.summarize_after} "
                      f"· keep {s.keep_recent}",
            "web_search": s.web_search + (f" · {s.web_results} pages" if s.web_search != "off"
                                          else ""),
            "sql_database": s.sql_database or "off",
            "corrective": f"grade passages · {s.max_retries} retry · then the web"
                          if s.web_search != "off" else f"grade passages · {s.max_retries} retry",
            "agent_max_steps": str(s.agent_max_steps),
            "pdf_parser": s.pdf_parser,  # Section 10
            "image_descriptions": s.image_descriptions + (
                f" ({s.vision_model or s.llm_model})" if s.image_descriptions == "llm" else ""),
            "auth": (f"on · tokens last {s.jwt_minutes} min · the database belongs to "
                     f"{s.default_tenant}") if s.auth == "on" else "off (one company)",
            "guardrails": (f"input {s.input_guard} · documents {s.scan_documents} · output "  # 14
                           + (f"on · grounding {s.grounding_check}" if s.output_guard
                              else "off")
                           + (" · NeMo output check" if s.nemo_output_check else "")),  # 14b
            "cache": s.cache + (f" · threshold {s.semantic_cache_threshold:g}"  # Section 15
                                if s.cache == "semantic" else "")
                     + (f" · {s.cache_ttl_hours:g} h" if s.cache != "off" else ""),
            "model_routing": (f"rules · hard questions → {s.strong_model}"
                              if s.model_routing == "rules" else "off"),
            "token_budget": f"passages {s.context_token_budget or 'all'} · answer "
                            f"{s.max_answer_tokens or 'no limit'}",
            "daily_budget": f"${s.user_daily_budget_usd:.2f} per user"
                            if s.user_daily_budget_usd else "none",
            "logs": f"{s.log_format} · {s.log_level}"  # Section 16
                    + (" · with questions" if s.log_content else ""),
            "tracing": {"off": "off", "langsmith": f"LangSmith ({s.langsmith_project})",
                        "otel": f"OpenTelemetry → {s.otel_exporter}",
                        "both": f"LangSmith + OpenTelemetry → {s.otel_exporter}"}[s.tracing],
            "metrics": "GET /metrics (Prometheus)" if s.metrics else "off",
            "feedback": f"👍/👎 · answers kept {s.feedback_keep_days} days",
            "ingestion": ("in the API process" if s.ingest_queue == "inline"  # Section 17
                          else f"Redis queue · workers · {s.ingest_retries} retries")
                         + " · incremental (index)",
        },
        defaults=services.chat.defaults,
        choices={
            "retrieval_mode": list(typing.get_args(RetrievalMode)),
            "reranker": available_rerankers(),  # cross-encoder only if its extra is installed
            "query_transform": list(typing.get_args(QueryTransform)),
            "rag_prompt_version": ["latest", *versions("rag_answer")],
            "orchestration": list(typing.get_args(Orchestration)),
        },
        prompts=[PromptInfo(version=p.version, description=p.description,
                            system=p.system, human=p.human)
                 for p in (load_prompt("rag_answer", v) for v in versions("rag_answer"))],
        graph=GraphInfo(nodes=list(graph.nodes),
                        edges=[GraphEdge(source=e.source, target=e.target,
                                         conditional=e.conditional) for e in graph.edges]),
        supported_types=sorted(SUPPORTED),
        max_upload_mb=s.max_upload_mb,
        api_key_required=s.api_key is not None or s.auth == "on",
        auth=s.auth,
    )


def user_out(user: User | None, settings: Settings) -> UserOut:
    """Section 11: GET /me. AUTH=off: one local user who may do everything."""
    if user is None:
        return UserOut(id="local", tenant=settings.default_tenant, name="local", role="admin",
                       groups=["everyone"], database=True)
    return UserOut(id=user.id, tenant=user.tenant, name=user.name, role=user.role,
                   groups=user.can_read(), database=user.tenant == settings.default_tenant)
