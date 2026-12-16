# 17 · Scalable ingestion with background workers

**What's missing:** since Section 6, an upload is processed inside the API server, after
it answers 202. A 50-page PDF with image descriptions ties the server up for a minute, a
restart loses the job, and one server can only ingest one file at a time. Worse, ingesting
only ever **added**. Change "24 days of paid leave" to "26 days" in the handbook, upload
it again, and both chunks are stored: DocuMind can answer with the old number. And there
is no way to delete one document, or to re-chunk everything after changing `CHUNK_SIZE`.

This section makes ingestion **incremental** (store what changed, delete what is gone,
skip the rest) and lets it run in **workers**, outside the API:

```mermaid
flowchart LR
    U["POST /documents<br/>202 + job id"] --> Q["Redis<br/>queue + job status"]
    Q --> W1["worker 1"]
    Q --> W2["worker 2"]
    W1 --> I["index<br/>hash · settings · chunk ids"]
    W2 --> I
    I -->|"only new chunks"| V["Qdrant"]
    I -->|"gone chunks deleted"| V
    J["GET /jobs/{id}"] --> Q
    style Q fill:#3a3220,stroke:#D4A537
    style W1 fill:#3a3220,stroke:#D4A537
    style W2 fill:#3a3220,stroke:#D4A537
    style I fill:#3a3220,stroke:#D4A537
```

```bash
git diff 16-observability 17-ingestion-workers --stat
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 17.1 | Why uploads shouldn't block the API, and how queues work | 🎓 Theory |
| 17.2 | Incremental indexing: added, updated, unchanged | 🛠️ Code |
| 17.3 | Deleting a document, and re-indexing after a settings change | 🛠️ Code |
| 17.4 | Job status that any process can read: a Redis hash per job | 🛠️ Code |
| 17.5 | RQ workers: one task per file, retries, timeouts, failures | 🛠️ Code |
| 17.6 | Scaling out, and the same design on Google Cloud | 🛠️ Code |

---

## 🎓 17.1 Why uploads shouldn't block the API

The API's job is to answer people quickly. Ingestion is slow, bursty, and can be retried.
Mixing the two means a batch of 500 uploads slows every chat answer, and a deploy in the
middle of it loses work. A **queue** separates them:

| | In the API (Section 6) | A queue + workers (this section) |
|---|---|---|
| Who does the work | the API process, after answering | any number of worker processes |
| A spike of uploads | slows the chat | waits in the queue |
| The API restarts | running jobs are lost | the tasks and statuses are in Redis |
| A network error | the file fails | the task runs again (10 s, then 60 s) |
| More throughput | a bigger server | start more workers |

**Celery or RQ?** Both put tasks in Redis and run them in workers. Celery has more
(several brokers, routing, chords, beat schedules) and more to configure. RQ is Redis only
and is a function call: `queue.enqueue(ingest_file_job, ...)`. We use **RQ** with its
`SimpleWorker`, which also runs on Windows. Moving to Celery changes `app/workers/queue.py`
and nothing else.

The choice is a setting:

```
INGEST_QUEUE=inline   the API process ingests (the default: nothing to start)
INGEST_QUEUE=redis    workers do: uv sync --extra workers, then uv run python -m app.workers
```

## 🛠️ 17.2 Incremental indexing

`app/ingestion/index.py`. A small table (`INDEX_DB`, SQLite) remembers, per tenant and
file: the file's **hash**, a hash of the **settings** it was chunked with, and the **ids**
of its chunks. A chunk's id is a hash of where it came from and what it says
(`chunk_id()`), so an unchanged chunk keeps its id. Then, for each file:

| Action | When | What is done |
|---|---|---|
| `unchanged` | same bytes, same settings, same group | nothing: **0 model calls** |
| `added` | never indexed | every chunk stored (and any chunk of that name stored before Section 17 deleted first) |
| `updated` | the file changed | only chunks with a **new id** are embedded; old ids no longer in the file are **deleted** |

Measured on the 6 sample files (38 chunks), with real OpenAI embeddings and Qdrant:

```
                                  embedded   stored   time
Section 16's ingest, first          38         38      0.60 s
  same 6 files again                38         38      0.66 s   (paid again)
  handbook edited (24 → 26 days)    10         39      0.44 s   both "24" and "26" are found
Section 17's index, first           38         38      3.01 s
  same 6 files again                 0         38      0.00 s   6 × unchanged
  handbook edited (24 → 26 days)     1         38      0.42 s   updated +1 −1: only "26" is found
```

Two things to notice. The edit now costs **one** embedding, and the old "24 days" chunk is
gone, so the answer can't be stale. And the first run is slower (3.0 s against 0.6 s):
the index works file by file, with a delete and an upsert for each, where `ingest` sent
everything in one batch. That is exactly the work workers do in parallel (17.6).

`cli ingest` uses the index now:

```
$ uv run python -m app.cli ingest
  added     northwind_annual_report_2026.pdf            5 chunks
  ...
✅ 6 files for northwind · group everyone: 6 added · 38 chunks embedded, 0 removed
$ uv run python -m app.cli ingest
  unchanged northwind_annual_report_2026.pdf            5 chunks
  ...
✅ 6 files for northwind · group everyone: 6 unchanged · 0 chunks embedded, 0 removed
```

`--force` re-chunks anyway. LangChain has the same idea built in:
`langchain_core.indexing.index()` with a `RecordManager`. We write it out: it's about a
hundred lines, and it shows what such a tool has to get right.

## 🛠️ 17.3 Deletes and re-indexing

**Delete one document:** `DELETE /documents/{source}` (admins, their tenant only), `cli
delete SOURCE`, or ✕ next to the file in the UI. With an index record, the chunks are
deleted by id. Without one (ingested before Section 17), by a metadata filter.

```
$ uv run python -m app.cli delete northwind_offices.csv
🗑️  northwind_offices.csv (northwind): 5 chunks deleted
```

**Re-index after a settings change.** Change `CHUNK_SIZE` and every stored chunk was made
the old way. `settings_key()` hashes every setting that changes chunks or vectors (the
chunk strategy, size and overlap, contextual chunks, the embedding model, the PDF parser,
image descriptions). A record with another key is **stale**. `cli reindex` and
`POST /documents/reindex` (202 with a job, or 204 when nothing is stale) re-ingest just
those files, from where they were saved:

```
$ CHUNK_SIZE=400 uv run python -m app.cli reindex
  re-indexed northwind/northwind_annual_report_2026.pdf: 6 chunks (+6 −1)
  re-indexed northwind/northwind_benefits_faq.html: 5 chunks (+5 −0)
  re-indexed northwind/northwind_employee_handbook.md: 10 chunks (+10 −0)
  re-indexed northwind/northwind_it_security_policy.md: 8 chunks (+8 −1)
  re-indexed northwind/northwind_offices.csv: 5 chunks (+5 −0)
  re-indexed northwind/northwind_travel_expense_policy.docx: 7 chunks (+7 −1)
$ CHUNK_SIZE=400 uv run python -m app.cli reindex
✅ Nothing to re-index: every file was chunked with today's settings
```

Re-indexing embeds every chunk again (new vectors for the same ids). For a new
**embedding model** in production you'd go further: build a second collection, switch the
API to it when it's complete, then drop the old one. Users never search a half-built index.

## 🛠️ 17.4 Job status in Redis

Section 6 kept jobs in a dict inside the API. Now the process that runs a file isn't the
one that answers `GET /jobs/{id}`, so the status lives in Redis (`app/workers/jobs.py`):

```
documind:job:<id>   a Redis hash, deleted after JOB_TTL_DAYS
    meta            {"tenant": "northwind", "kind": "ingest", "created": "..."}
    file:0          {"name": "handbook.md", "status": "done", "chunks": 10, "action": "added", ...}
    file:1          {"name": "report.pdf", "status": "running"}
```

**One field per file:** two workers finishing two files of one job at the same moment each
write their own field, so no update is lost. The job's status is worked out when it's
read. Each file in `GET /jobs/{id}` now has its `status`, `action`, `added`, `removed` and
`seconds`. With `INGEST_QUEUE=inline` the same store lives in memory.

Measured: upload 3 files with no worker running, stop the API, start it again:

```
$ curl localhost:8017/jobs/53faf9b5...
{"status": "queued", "files": [{"name": "a_northwind_employee_handbook.md", "status": "queued", ...}, ...]}
```

The job and its tasks survived the restart. A worker started later finished them.

## 🛠️ 17.5 RQ workers: retries, timeouts, failures

`app/workers/queue.py` puts **one task per file** in the `documind-ingest` queue, so N
workers ingest N files at once. `app/workers/tasks.py` is what a worker runs:

```python
queue.enqueue(ingest_file_job, job_id, n, path, tenant, group, force,
              job_id=f"{job_id}-{n}", retry=Retry(max=2, interval=[10, 60]),
              job_timeout=900, on_failure=Callback(file_stopped))
```

Failures come in two kinds:

- **Transient:** OpenAI rate limits and 5xx, a network error, Qdrant restarting. The task
  raises and RQ runs it again after 10 s, then 60 s (`INGEST_RETRIES`). The error is
  checked through its causes: Qdrant's client wraps the network error in its own exception.
- **Permanent:** a broken PDF. Trying again gives the same error, so the file is marked
  `failed` at once and the other files carry on.

Retrying is only safe because indexing is **idempotent**: the same file stored twice is
stored once (same ids). A file that runs past `INGEST_JOB_TIMEOUT` is stopped; the
`on_failure` callback marks it failed after the last attempt, even when the worker couldn't
reach the vector database at all, so a job never shows a file as running forever.

Measured: Qdrant stopped, one worker started, then Qdrant started again:

```
Job 53faf9b5...-0: scheduled for retry at 09:22:09, 1 remaining
Job 53faf9b5...-1: scheduled for retry at 09:22:13, 1 remaining
Job 53faf9b5...-2: scheduled for retry at 09:22:17, 1 remaining
Job 53faf9b5...-0: scheduled for retry at 09:23:11, 0 remaining   (Qdrant still starting)
Job OK (53faf9b5...-1)
Job OK (53faf9b5...-2)
Job OK (53faf9b5...-0)
→ {"status": "done", "chunks": 20, files: 3 × "added"}
```

Chroma stores its index in local files that are not safe for several processes: with
more than one worker, use Qdrant (`VECTOR_STORE=qdrant`). `python -m app.workers` warns.

## 🛠️ 17.6 Scaling out, and Google Cloud

18 files (the sample set three times, 114 chunks), uploaded with `INGEST_QUEUE=redis`.
The API answered 202 in about 0.1 s every time. Time from the upload to the job's `done`,
with the workers already running:

```
workers   upload → done   sum of the files' own times
   1          8.47 s            8.13 s
   2          4.62 s            8.69 s
   4          2.55 s            8.58 s
```

The work per file stays the same (about 8.5 s in total); the workers share it. Starting
the workers for the upload (Python imports included) added about 5 s: 13.98, 10.18 and
8.67 s. That's why workers keep running instead of starting per task.

**On Google Cloud** (written for the Section 19 deployment, not applied yet):

| Here | Google Cloud |
|---|---|
| Redis in Docker | **Memorystore for Redis**, in the same VPC as Cloud Run |
| `python -m app.workers` | the same container image as a **Cloud Run worker pool** (always on), or a **Cloud Run job** run with `--burst` when there's work |
| the upload folder | a **Cloud Storage** bucket: the API and the workers don't share a disk |
| `INDEX_DB` (SQLite) | Postgres (Cloud SQL): one index for all workers |
| more workers | more instances; each takes the next task |

The task carries a file **path**, so the API and the workers must see the same files: one
machine here, a bucket in the cloud.

---

## What changed

| File | Change |
|---|---|
| `app/ingestion/index.py` | **new:** `DocumentIndex` (per file: hash, settings key, chunk ids), `index_file` (added / updated / unchanged), `delete_file`, `settings_key`, stale records |
| `app/ingestion/pipeline.py` | `prepare()` (load, chunk, context, screen, stamp) split out of `ingest()` |
| `app/workers/` | **new:** `jobs.py` (memory and Redis job stores), `tasks.py` (`Ingestor`, transient vs permanent errors, the RQ task and failure callback), `queue.py` (`InlineQueue`, `RedisQueue`), `__main__.py` (`python -m app.workers`) |
| `app/api/services.py` | `DocumentService` uses the index, a job store and a queue; `delete_document`, `reindex`; `INGEST_QUEUE` picks inline or redis |
| `app/api/routes/documents.py` | **new:** `DELETE /documents/{source}`, `POST /documents/reindex` |
| `app/api/schemas.py` | each file in a job: `status`, `action`, `added`, `removed`, `seconds`; a job's `kind` |
| `app/cli.py` | `ingest` is incremental (`--force`); **new** `delete` and `reindex` commands |
| `app/config.py`, `.env.example` | `INGEST_QUEUE`, `INDEX_DB`, `INGEST_RETRIES`, `INGEST_JOB_TIMEOUT`, `JOB_TTL_DAYS` |
| `pyproject.toml` | the `workers` extra: `rq`, `redis` |
| `ui/` | ✕ to delete a document, each file's action after an upload, the Workers diagram |
| `tests/test_workers.py` | **new:** 15 tests, offline (fakeredis, a real RQ `SimpleWorker` in burst mode) |

## ▶️ Try it

```bash
git checkout 17-ingestion-workers
uv sync --extra workers
# copy the new "Ingestion workers" block from .env.example into .env

uv run pytest                                     # 553 passed, 37 skipped, 1 xfailed
uv run pytest tests/test_workers.py -v            # this section's 15, offline

# Incremental ingestion, no Redis needed
uv run python -m app.cli ingest                   # added
uv run python -m app.cli ingest                   # unchanged: 0 chunks embedded
#   edit one sentence in data/sample/northwind_employee_handbook.md, then:
uv run python -m app.cli ingest                   # updated (+1 −1)
CHUNK_SIZE=400 uv run python -m app.cli reindex

# Workers
docker compose up -d redis qdrant
INGEST_QUEUE=redis VECTOR_STORE=qdrant uv run python -m app.cli serve
INGEST_QUEUE=redis VECTOR_STORE=qdrant uv run python -m app.workers     # in 2 terminals
uv run streamlit run ui/streamlit_app.py          # upload several files at once
```

What to look for:

- Upload the sample files twice: the second time each one says `unchanged`.
- With no worker running, an upload stays `queued`. Start a worker and it runs.
- Stop the API while files are queued, start it again: `GET /jobs/{id}` still answers.
- Stop Qdrant while a worker ingests: the worker log says `scheduled for retry`.

## ✍️ Exercises

1. Add `GET /documents/stale`: which files `reindex` would re-ingest, without doing it.
2. Show the queue's length in `/health/ready` and as a Prometheus gauge
   (`documind_ingest_queue_length`). Alert when it stays above 100 for 10 minutes.
3. Re-index into a **new collection** (`COLLECTION_NAME=documind_v2`), then switch: what
   has to change so users never search a half-built index?
4. Give small files priority: a second queue, `documind-ingest-high`, for files under
   100 KB. Workers listen to both, high first.
5. Replace RQ with Celery in `app/workers/queue.py`. What else had to change? What did
   you get for it?
6. `langchain_core.indexing.index()` does what `index_file` does. Rewrite `index_file`
   with it and an `SQLRecordManager`. Which of our actions does it report, and which not?

## ⏭️ Still missing

When OpenAI is slow or down, the chat itself has no retries with backoff, no timeouts and
no fallback model: users wait, then get an error. One user can still send 1,000 requests
a minute. **Next:** 18 · Reliability and resilience (retries with backoff, timeouts and
circuit breakers, fallback models with `with_fallbacks()`, rate limiting per user, graceful
degradation) → `git checkout 18-reliability` *(coming)*
