"""
Section 17: incremental indexing, job stores, the Redis queue and its workers.

Offline: an in-memory vector store, fake embeddings that count their calls, and
fakeredis instead of a Redis server. The RQ worker is real (SimpleWorker, burst mode).
"""

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from app.api.main import create_app
from app.api.services import DocumentService, build_services
from app.ingestion.index import DocumentIndex, delete_file, index_file, settings_key
from app.ingestion.pipeline import ingest
from app.workers import Ingestor, MemoryJobStore
from app.workers.jobs import PREFIX, RedisJobStore

fakeredis = pytest.importorskip("fakeredis")

POLICY = """# Travel policy

## Hotels

Hotels up to {hotel} euros a night are approved without asking.

## Trains

Second class for trips under four hours. First class needs a manager's approval.

## Meals

Meals are paid up to 40 euros a day, with receipts.
"""


class CountingEmbeddings(DeterministicFakeEmbedding):
    """Fake vectors, and how many texts were embedded: a model call costs money."""

    embedded: int = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return super().embed_documents(texts)


class FailingEmbeddings(DeterministicFakeEmbedding):
    """The embedding API can't be reached: a transient error."""

    def embed_documents(self, texts):
        request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
        raise openai.APIConnectionError(request=request)


@pytest.fixture
def chunked(settings):
    """Small markdown chunks: one per section of POLICY."""
    return settings.model_copy(update={"chunk_strategy": "markdown", "chunk_size": 200,
                                       "chunk_overlap": 0, "contextual_chunks": "off"})


@pytest.fixture
def store():
    return InMemoryVectorStore(CountingEmbeddings(size=16))


def write_policy(folder, hotel=150, name="travel_policy.md"):
    path = folder / name
    path.write_text(POLICY.format(hotel=hotel), encoding="utf-8")
    return path


def texts(store) -> list[str]:
    return [record["text"] for record in store.store.values()]


# ---------------------------------------------------------------
# The index: added · unchanged · updated · deleted · stale
# ---------------------------------------------------------------
def test_an_unchanged_file_is_skipped_without_a_model_call(chunked, store, tmp_path):
    index, path = DocumentIndex(), write_policy(tmp_path)
    first = index_file(path, store, chunked, index)
    assert (first.action, first.added, first.removed) == ("added", first.chunks, 0)
    assert first.chunks >= 3
    calls = store.embedding.embedded

    again = index_file(path, store, chunked, index)
    assert (again.action, again.added, again.chunks) == ("unchanged", 0, first.chunks)
    assert store.embedding.embedded == calls  # nothing was embedded again
    assert len(store.store) == first.chunks


def test_a_changed_file_replaces_only_its_changed_chunk(chunked, store, tmp_path):
    """The Section 17 bug: before, both "150 euros" and "180 euros" were stored."""
    index = DocumentIndex()
    first = index_file(write_policy(tmp_path, 150), store, chunked, index)
    calls = store.embedding.embedded

    second = index_file(write_policy(tmp_path, 180), store, chunked, index)
    assert (second.action, second.added, second.removed) == ("updated", 1, 1)
    assert store.embedding.embedded == calls + 1  # one chunk embedded, not all of them
    assert len(store.store) == first.chunks
    stored = " ".join(texts(store))
    assert "180 euros" in stored and "150 euros" not in stored


def test_chunks_stored_before_the_index_are_replaced_not_duplicated(chunked, store, tmp_path):
    """Ingested with Section 16's `ingest` (no index record): the first index_file
    removes those chunks by metadata, then stores the new ones."""
    ingest(write_policy(tmp_path, 150), store, chunked)
    old = len(store.store)
    result = index_file(write_policy(tmp_path, 180), store, chunked, DocumentIndex())
    assert result.action == "added" and len(store.store) == old
    assert "150 euros" not in " ".join(texts(store))


def test_deleting_a_document_removes_its_chunks_and_its_record(chunked, store, tmp_path):
    index = DocumentIndex()
    index_file(write_policy(tmp_path), store, chunked, index)
    other = index_file(write_policy(tmp_path, name="other.md"), store, chunked, index)
    removed = delete_file("travel_policy.md", store, index, chunked.default_tenant)
    assert removed == other.chunks  # the same text: as many chunks
    assert {r["metadata"]["source"] for r in store.store.values()} == {"other.md"}
    assert index.get(chunked.default_tenant, "travel_policy.md") is None


def test_new_chunk_settings_make_every_file_stale(chunked, store, tmp_path):
    index, path = DocumentIndex(), write_policy(tmp_path)
    index_file(path, store, chunked, index)
    assert index.stale(chunked) == []

    bigger = chunked.model_copy(update={"chunk_size": 2000})
    assert settings_key(bigger) != settings_key(chunked)
    assert [r.source for r in index.stale(bigger)] == ["travel_policy.md"]
    calls = store.embedding.embedded
    result = index_file(path, store, bigger, index)  # same bytes, other settings
    assert result.action == "updated" and result.added == result.chunks  # all again
    assert store.embedding.embedded == calls + result.chunks
    assert len(store.store) == result.chunks  # stored once: same ids, new vectors
    assert index.stale(bigger) == []


def test_the_index_is_per_tenant(chunked, store, tmp_path):
    index, path = DocumentIndex(), write_policy(tmp_path)
    index_file(path, store, chunked, index, tenant="northwind")
    other = index_file(path, store, chunked, index, tenant="bramblewood")
    assert other.action == "added"  # same file, another company: its own chunks
    delete_file("travel_policy.md", store, index, "bramblewood")
    assert {r["metadata"]["tenant"] for r in store.store.values()} == {"northwind"}


# ---------------------------------------------------------------
# Job stores: memory and Redis
# ---------------------------------------------------------------
@pytest.fixture(params=["memory", "redis"])
def jobs(request):
    if request.param == "memory":
        return MemoryJobStore()
    return RedisJobStore(fakeredis.FakeRedis(), ttl_days=1)


def test_a_jobs_status_comes_from_its_files(jobs):
    job = jobs.create("j1", ["a.md", "b.md"], "northwind")
    assert job.status == "queued" and [f.status for f in job.files] == ["queued", "queued"]
    jobs.update("j1", 0, status="running")
    assert jobs.get("j1")[0].status == "running"
    jobs.update("j1", 0, status="done", chunks=3, action="added", added=3, removed=0)
    jobs.update("j1", 1, status="failed", error="Could not read or store this file.")
    job, tenant = jobs.get("j1")
    assert (job.status, job.chunks, tenant) == ("done", 3, "northwind")  # one file made it
    assert job.files[1].error and job.files[0].action == "added"
    assert jobs.get("nope") is None


def test_redis_jobs_expire_and_each_file_is_its_own_field():
    redis = fakeredis.FakeRedis()
    store = RedisJobStore(redis, ttl_days=7)
    store.create("j1", ["a.md", "b.md"], "northwind")
    assert 0 < redis.ttl(PREFIX + "j1") <= 7 * 24 * 3600
    assert sorted(redis.hkeys(PREFIX + "j1")) == [b"file:0", b"file:1", b"meta"]
    # a second API process (or a worker) sees the same job
    assert RedisJobStore(redis).get("j1")[0].files[1].name == "b.md"


# ---------------------------------------------------------------
# Failures: transient → retried, permanent → failed at once
# ---------------------------------------------------------------
def test_a_transient_error_is_raised_for_a_retry_until_the_last_attempt(chunked, tmp_path):
    jobs, path = MemoryJobStore(), write_policy(tmp_path)
    ingestor = Ingestor(InMemoryVectorStore(FailingEmbeddings(size=16)), chunked, jobs,
                        DocumentIndex())
    jobs.create("j1", [path.name], "northwind")
    with pytest.raises(openai.APIConnectionError):
        ingestor.run_file("j1", 0, str(path), "northwind", "everyone", last_attempt=False)
    file = jobs.get("j1")[0].files[0]
    assert file.status == "queued" and "retrying" in file.error

    ingestor.run_file("j1", 0, str(path), "northwind", "everyone", last_attempt=True)
    job = jobs.get("j1")[0]
    assert job.status == "failed" and "could not be reached" in job.files[0].error


def test_a_broken_file_fails_alone(chunked, store, tmp_path):
    jobs, good = MemoryJobStore(), write_policy(tmp_path)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7 this is not really a PDF")
    ingestor = Ingestor(store, chunked, jobs, DocumentIndex())
    jobs.create("j1", [broken.name, good.name], "northwind")
    for n, path in enumerate([broken, good]):
        ingestor.run_file("j1", n, str(path), "northwind", "everyone", last_attempt=False)
    job = jobs.get("j1")[0]  # permanent: no retry, even though attempts were left
    assert [f.status for f in job.files] == ["failed", "done"] and job.status == "done"


def test_errors_are_transient_through_their_causes():
    from app.workers.tasks import is_transient

    request = httpx.Request("POST", "http://localhost:6333/collections")
    down = httpx.ConnectError("refused", request=request)
    try:
        try:
            raise down
        except httpx.ConnectError as error:
            raise RuntimeError("the vector store could not be reached") from error
    except RuntimeError as wrapped:
        assert is_transient(wrapped)  # wrapped, but caused by a network error
    assert is_transient(openai.RateLimitError("slow down", response=httpx.Response(
        429, request=request), body=None))
    assert not is_transient(ValueError("not a PDF"))


def test_the_last_failed_attempt_marks_the_file_failed_even_without_an_ingestor(
        monkeypatch):
    """The vector database was down for every attempt: the worker never built its
    ingestor, but the job must not show the file as queued forever."""
    from types import SimpleNamespace

    from app.workers import tasks

    redis = fakeredis.FakeRedis()
    jobs = RedisJobStore(redis)
    jobs.create("j1", ["a.md"], "northwind")
    monkeypatch.setattr(tasks, "_ingestor", None)
    monkeypatch.setattr(RedisJobStore, "from_settings", classmethod(lambda cls, s: jobs))
    error = ConnectionError("refused")

    tasks.file_stopped(SimpleNamespace(retries_left=1, args=("j1", 0)), redis,
                       ConnectionError, error, None)
    assert jobs.get("j1")[0].files[0].status == "queued"  # it will run again
    tasks.file_stopped(SimpleNamespace(retries_left=0, args=("j1", 0)), redis,
                       ConnectionError, error, None)
    file = jobs.get("j1")[0].files[0]
    assert file.status == "failed" and "could not be reached" in file.error


# ---------------------------------------------------------------
# The Redis queue and a real RQ worker (fakeredis, burst mode)
# ---------------------------------------------------------------
def test_redis_queue_files_are_ingested_by_a_worker(chunked, store, tmp_path, monkeypatch):
    pytest.importorskip("rq")
    from rq import SimpleWorker

    from app.workers import tasks
    from app.workers.queue import RedisQueue

    redis = fakeredis.FakeRedis()
    jobs = RedisJobStore(redis)
    # the worker's ingestor: the same store and jobs as the test (a real one builds its own)
    monkeypatch.setattr(tasks, "_ingestor", Ingestor(store, chunked, jobs, DocumentIndex()))
    settings = chunked.model_copy(update={"ingest_retries": 0})
    queue = RedisQueue.from_settings(settings, connection=redis)
    service = DocumentService(store, settings, jobs=jobs, queue=queue)

    paths = [write_policy(tmp_path), write_policy(tmp_path, 99, name="other.md")]
    job = service.create_job([p.name for p in paths])
    service.enqueue(job, paths)
    assert queue.waiting() == 2 and service.get_job(job.id).status == "queued"

    SimpleWorker([queue.queue], connection=redis).work(burst=True)
    done = service.get_job(job.id)
    assert queue.waiting() == 0
    assert done.status == "done" and [f.action for f in done.files] == ["added", "added"]
    assert done.chunks == len(store.store)


# ---------------------------------------------------------------
# The API: DELETE /documents/{source} · POST /documents/reindex
# ---------------------------------------------------------------
def test_api_deletes_one_document_and_reindexes_stale_files(chunked, tmp_path):
    settings = chunked.model_copy(update={"upload_dir": str(tmp_path / "uploads")})
    store = InMemoryVectorStore(CountingEmbeddings(size=16))
    services = build_services(settings, llm=FakeListChatModel(responses=["x"]),
                              vector_store=store)
    with TestClient(create_app(services)) as client:
        body = POLICY.format(hotel=150).encode()
        job = client.post("/documents", files=[("files", ("travel.md", body, "text/markdown")),
                                               ("files", ("other.md", body, "text/markdown"))])
        assert client.get(f"/jobs/{job.json()['id']}").json()["status"] == "done"

        again = client.post("/documents", files=[("files", ("travel.md", body, "text/markdown"))])
        assert client.get(f"/jobs/{again.json()['id']}").json()["files"][0]["action"] == \
            "unchanged"

        assert client.post("/documents/reindex").status_code == 204  # nothing is stale
        everything = client.post("/documents/reindex", params={"everything": True})
        assert everything.status_code == 202 and everything.json()["kind"] == "reindex"
        assert len(everything.json()["files"]) == 2

        assert client.delete("/documents/travel.md").status_code == 204
        sources = [d["source"] for d in client.get("/documents").json()["documents"]]
        assert sources == ["other.md"]
        response = client.delete("/documents/travel.md")
        assert (response.status_code, response.json()["error"]["code"]) == \
            (404, "document_not_found")
