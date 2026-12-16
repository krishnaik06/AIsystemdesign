"""
Section 17: the work itself, one file at a time, wherever it runs.

    Ingestor.run_file(...)     index one file and write its result to the job store.
                               INGEST_QUEUE=inline: called in the API process.
    ingest_file_job(...)       the same, as an RQ task: a worker calls it.

A worker is a separate process (uv run python -m app.workers). It builds its own vector
store, index and job store from the same settings as the API, ONCE, the first time it
gets a task, then reuses them for every task after.

Failures, two kinds:

    permanent   a broken PDF, an unsupported file: trying again gives the same error.
                The file is marked failed, the others carry on.
    transient   OpenAI rate limit, a network error, the vector database restarting:
                raise, and RQ runs the task again (INGEST_RETRIES, after 10 s, then 60 s).
                Only the last attempt marks the file failed.

Retrying is only safe because indexing is IDEMPOTENT: chunk ids are hashes of what the
chunks say, so a file indexed twice is stored once (app/ingestion/index.py).
"""

import logging
import time
from pathlib import Path

import httpx
import openai
from langchain_core.vectorstores import VectorStore

from app.ingestion.index import DocumentIndex, index_file
from app.observability import logs

log = logging.getLogger("documind.workers")

# Worth trying again: the same request may work in a minute.
TRANSIENT: tuple[type[BaseException], ...] = (
    openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError,
    httpx.TransportError,  # a server that didn't answer (connect, read, timeout)
    ConnectionError, TimeoutError)
try:  # Qdrant down: its client wraps the httpx error in its own exception
    from qdrant_client.http.exceptions import ResponseHandlingException

    TRANSIENT += (ResponseHandlingException,)
except ImportError:
    pass


def is_transient(error: BaseException) -> bool:
    """The error, or one it was raised from (`raise ... from`), is worth a retry."""
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, TRANSIENT):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


class Ingestor:
    """Everything one file needs: where to store it, what is stored, who to tell."""

    def __init__(self, vector_store: VectorStore, settings, jobs, index: DocumentIndex,
                 llm=None, cache=None):
        self.vector_store, self.settings, self.jobs = vector_store, settings, jobs
        self.index, self.llm, self.cache = index, llm, cache

    @classmethod
    def from_settings(cls, settings) -> "Ingestor":
        """A worker's own copy of the providers (the API builds its own in services.py)."""
        from app.cache import AnswerCache
        from app.providers.embeddings import get_embeddings
        from app.providers.vectorstore import get_vector_store
        from app.workers.jobs import RedisJobStore

        store = get_vector_store(settings, get_embeddings(settings))
        cache = AnswerCache(settings.cache_db) if settings.cache != "off" else None
        return cls(store, settings, RedisJobStore.from_settings(settings),
                   DocumentIndex.from_settings(settings), cache=cache)

    def run_file(self, job_id: str, n: int, path: str, tenant: str, group: str,
                 force: bool = False, last_attempt: bool = True) -> None:
        token = logs.request_id.set(job_id[:12])  # every log line of this file: the job id
        try:
            self._run(job_id, n, Path(path), tenant, group, force, last_attempt)
        finally:
            logs.request_id.reset(token)

    def _run(self, job_id: str, n: int, path: Path, tenant: str, group: str, force: bool,
             last_attempt: bool) -> None:
        start = time.perf_counter()
        self.jobs.update(job_id, n, status="running", error=None)
        try:
            result = index_file(path, self.vector_store, self.settings, self.index, self.llm,
                                tenant=tenant, group=group, force=force)
        except Exception as error:
            if not is_transient(error):  # permanent: one bad file must not stop the others
                self._failed(job_id, n, path.name, "Could not read or store this file.")
                return
            if not last_attempt:  # let the queue try again; say so meanwhile
                self.jobs.update(job_id, n, status="queued",
                                 error=f"retrying after {type(error).__name__}")
                log.warning("ingest %s: %s, will retry", path.name, type(error).__name__)
                raise
            self._failed(job_id, n, path.name, "The model or the database could not be "
                                               "reached.")
            return
        seconds = round(time.perf_counter() - start, 2)
        self.jobs.update(job_id, n, status="done", chunks=result.chunks, action=result.action,
                         added=result.added, removed=result.removed, seconds=seconds)
        log.info("ingested %s: %s", path.name, result.action,
                 extra={"added": result.added, "removed": result.removed, "seconds": seconds})
        if result.action != "unchanged" and self.cache is not None:
            self.cache.clear()  # Section 15: the documents changed

    def _failed(self, job_id: str, n: int, name: str, message: str) -> None:
        log.exception("ingest %s failed (job %s)", name, job_id[:12])
        self.jobs.update(job_id, n, status="failed", error=message)


# ---------------------------------------------------------------
# RQ: what a worker runs
# ---------------------------------------------------------------
_ingestor: Ingestor | None = None


def worker_ingestor() -> Ingestor:
    """Built once per worker process, at its first task."""
    global _ingestor
    if _ingestor is None:
        from app.config import get_settings

        _ingestor = Ingestor.from_settings(get_settings())
    return _ingestor


def ingest_file_job(job_id: str, n: int, path: str, tenant: str, group: str,
                    force: bool = False) -> None:
    """One file of one job. RQ imports this function by its name: it must be top level."""
    from rq import get_current_job

    rq_job = get_current_job()
    last = rq_job is None or not rq_job.retries_left
    worker_ingestor().run_file(job_id, n, path, tenant, group, force, last_attempt=last)


def file_stopped(job, connection, exc_type, exc_value, traceback) -> None:
    """RQ's on_failure: the task raised, or was stopped (INGEST_JOB_TIMEOUT). Make sure
    the job doesn't show this file as running forever."""
    if job.retries_left:  # it will run again
        return
    if _ingestor is not None:
        jobs = _ingestor.jobs
    else:  # the ingestor could not even be built (the vector database is down): only Redis
        from app.config import get_settings
        from app.workers.jobs import RedisJobStore

        jobs = RedisJobStore.from_settings(get_settings())
    job_id, n = job.args[0], job.args[1]
    reason = "the model or the database could not be reached" if exc_value is not None and \
        is_transient(exc_value) else (exc_type.__name__ if exc_type else "error")
    jobs.update(job_id, n, status="failed", error=f"Stopped: {reason}")
