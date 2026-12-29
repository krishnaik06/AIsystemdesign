# 06 · API Layer with FastAPI

**Where it fits:** after Section 5, DocuMind gives good, checked, streamed answers. But only two
programs can use it: the CLI and the Streamlit app, and both import the Python code directly. A
mobile app, a Slack bot, another team's service or a new front-end can't. This section puts
DocuMind behind an **HTTP API**, so any program in any language can ask questions and upload
documents. The graph from Sections 1-5 doesn't change at all.

```mermaid
flowchart LR
    C["any client<br/>curl · script · UI"] -- HTTP --> M["middleware<br/>request id · timing · errors"]
    M --> R["routes/<br/>/chat · /chat/stream · /documents<br/>/jobs · /health"]
    R -- "handed by deps.py" --> S["services.py<br/>ChatService · DocumentService"]
    S --> G["graph + providers<br/>(Sections 1-5, unchanged)"]
    style M fill:#3a3220,stroke:#D4A537
    style R fill:#3a3220,stroke:#D4A537
    style S fill:#3a3220,stroke:#D4A537
```

See what changed:

```bash
git diff 05-generation 06-api --stat
git diff 05-generation 06-api -- app/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 6.1 | Designing an API for AI apps: sync vs async, streaming vs polling | 🎓 |
| 6.2 | The contract: request and response schemas | 🛠️ |
| 6.3 | Layers and dependency injection: routes → services → providers | 🛠️ |
| 6.4 | `POST /chat` and streaming `POST /chat/stream` (Server-Sent Events) | 🛠️ |
| 6.5 | `POST /documents`: upload, background job, polling | 🛠️ |
| 6.6 | Errors: one shape, the right status, nothing leaked | 🛠️ |
| 6.7 | Health checks, request ids, an API key, and running it | 🛠️ |

---

## 🎓 6.1 Designing an API for AI apps

An AI endpoint isn't like a typical web endpoint, which answers in 50 ms for a fraction of a cent:

| | Typical endpoint | AI endpoint |
|---|---|---|
| Time | milliseconds | **seconds** (an answer), **minutes** (ingesting a big file) |
| Cost | ~free | **tokens on every call**: an open endpoint is a bill anyone can run up |
| Output | ready all at once | **produced bit by bit**: the user can read while the model writes |
| Failures | your bugs | your bugs **and** the LLM provider's: rate limits, outages, timeouts |

Those differences lead to the design choices of this section.

**How long the work takes decides the pattern:**

| Work | Takes | Pattern | DocuMind |
|---|---|---|---|
| short | < 1 s | plain request → response | `GET /health`, `GET /documents` |
| an answer | 2-20 s | **stream** the result as it is produced | `POST /chat/stream` (SSE) |
| ingestion | seconds to minutes | **job + polling**: `202 Accepted`, then `GET /jobs/{id}` | `POST /documents` |

Why not just wait for ingestion? Clients, proxies and load balancers time out after 30-60 s.
Why not poll for answers? The user wants to see the words arrive, and polling every second is
both slower and more requests.

**Sync vs async.** FastAPI runs an `async def` route on the event loop, and a plain `def` route in
a worker thread. Our graph makes **blocking** calls (the OpenAI SDK, the vector database), so the
routes are plain `def`. An `async def` route that blocks would freeze *every* request while one
answer is being written. Going fully async (`graph.astream`, async clients everywhere) scales
further. That's an exercise.

**Stateless.** The client sends the conversation with every message (`history`). The server
remembers nothing between requests, so any server process can answer any request. Section 8 adds
server-side sessions.

## 🛠️ 6.2 The contract: [app/api/schemas.py](../../app/api/schemas.py)

Every request body and every response is a Pydantic model:

```python
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4_000)
    history: list[Message] = Field(default_factory=list, max_length=50)
    filters: Filters | None = None          # Section 3's metadata filters

class ChatResponse(BaseModel):
    answer: str
    route: Literal["chat", "documents"]
    answerable: bool
    citations: list[CitationOut]            # with Section 5's ✓ verified flag
    sources: list[SourceOut]
```

FastAPI uses these models three ways:

1. **Validation.** A bad request (an empty message, 5,000 characters, `role: "boss"`) never
   reaches our code. It gets a `422` that says which field is wrong.
2. **Output shaping.** `response_model` drops anything not declared, so the graph's internal
   state (the full chunks, scores, queries) can't leak into a response by accident.
3. **Documentation.** The interactive page at **http://localhost:8000/docs** is generated from
   these classes. Try every endpoint from there.

The limits (`max_length`) are about **cost and abuse**, not tidiness: every character in
`message` and `history` is a token you pay for.

## 🛠️ 6.3 Layers and dependency injection

```
routes/      HTTP only: read the request, call a service, return a response
services.py  the work: run the graph, save and ingest files. No HTTP inside
providers/   OpenAI, embeddings, the vector store (Sections 1-3)
```

A route never builds an LLM or opens a database. It **declares** what it needs, and FastAPI hands
it over:

```python
# routes/chat.py
@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    return service.answer(body)

# deps.py
def get_chat_service(services: Annotated[Services, Depends(get_services)]) -> ChatService:
    return services.chat            # built ONCE at startup, kept on app.state
```

The services are built once, in the app's **lifespan** ([main.py](../../app/api/main.py)), and
receive their providers ([services.py](../../app/api/services.py) `build_services`). Building a
graph or a database client per request would be slow.

The payoff is in [tests/test_api.py](../../tests/test_api.py). The tests hand `create_app()`
services built from a **fake LLM and an in-memory vector store**, then call the real HTTP
endpoints. No key, no network, and the whole API is tested in a few seconds.

```python
services = build_services(settings, llm=FakeListChatModel(...), vector_store=InMemoryVectorStore(...))
client = TestClient(create_app(services))
```

## 🛠️ 6.4 Chat: [app/api/routes/chat.py](../../app/api/routes/chat.py)

Two endpoints, same request body:

```bash
# wait, then get everything as JSON
curl -X POST localhost:8000/chat -H "content-type: application/json" \
     -d '{"message": "How many days of PTO do I get?"}'

# get the answer while it is written (-N: don't buffer)
curl -N -X POST localhost:8000/chat/stream -H "content-type: application/json" \
     -d '{"message": "How many days of PTO do I get?"}'
```

The stream is **Server-Sent Events**: plain text over an HTTP response that stays open.

```
event: step
data: {"node": "retrieve"}

event: token
data: {"text": "You get 24"}

event: token
data: {"text": " days"}

event: done
data: {"answer": "You get 24 days ... [1].", "citations": [...], "sources": [...]}
```

| Event | When | Data |
|---|---|---|
| `step` | a graph step finished | `{"node": "rerank"}`: a UI can show *"Ranking the passages…"* |
| `token` | new characters of the answer | `{"text": "…"}`: **only the new part**, append it |
| `done` | the end | the full `ChatResponse`, the same as `POST /chat` returns |
| `error` | something failed mid-stream | `{"code", "message", "request_id"}` |

It reuses Section 5's `stream_graph()`, so the CLI, the Streamlit app and the API all stream the
same way. `ChatService.stream()` turns its *"reply so far"* into *"new characters"*, so each
event stays small.

**Why SSE, not WebSockets?** The answer flows one way, server → client. SSE is ordinary HTTP:
it passes proxies, load balancers and auth headers unchanged. OpenAI's own API streams the same
way. WebSockets are for two-way traffic (voice, live collaboration).

**The catch:** once the first event is sent, the `200 OK` status is gone. A failure halfway
can't become a `500` anymore, so it arrives as an `error` **event**, and clients must handle it.

## 🛠️ 6.5 Documents: [app/api/routes/documents.py](../../app/api/routes/documents.py)

```bash
curl -X POST localhost:8000/documents -F "files=@data/sample/northwind_it_security_policy.md"
# 202 {"id": "3f9c…", "status": "queued", "files": [{"name": "northwind_it_security_policy.md", "chunks": null, ...}]}

curl localhost:8000/jobs/3f9c…
# 200 {"id": "3f9c…", "status": "done", "chunks": 7, "files": [{"name": "northwind_it_security_policy.md", "chunks": 7, ...}]}

curl localhost:8000/documents      # every file in the knowledge base, with its chunk count
```

1. **Check every file first**: a supported type (`415` if not), not empty, not over
   `MAX_UPLOAD_MB` (`413`). One bad file rejects the whole upload, so the client never has to
   guess which files were taken.
2. **Save** the files to `UPLOAD_DIR` (`data/uploads/`, git-ignored). The original is kept,
   so it can be re-ingested when the chunking changes.
3. **Answer `202 Accepted`** with a job, and ingest in a FastAPI **background task**, after the
   response is sent.
4. The client **polls** `GET /jobs/{id}`: `queued → running → done`, or `failed`. One unreadable
   file doesn't stop the others.

Two safety details worth copying:

- **File names can't escape the folder.** `Path(filename).name` turns `../../app/config.py`
  into `config.py`. Never build a path from an uploaded name without this (*path traversal*).
- **Never read more than the limit**: `file.read(max_bytes + 1)`, not `file.read()`.

> **Limits of this design.** Jobs live in a Python dict: a restart loses them, and with
> several server processes, a poll can reach a process that never saw the job. Production keeps
> jobs in Redis or a database and runs ingestion in a separate worker process (a task queue):
> that's Section 17.

## 🛠️ 6.6 Errors: [app/api/errors.py](../../app/api/errors.py)

Every error from every endpoint has **one shape**:

```json
{"error": {"code": "unsupported_file_type",
           "message": "tool.exe: supported types are .csv, .docx, ...",
           "request_id": "d1ed3f06cb58"}}
```

`code` is for programs (stable, never reworded); `message` is for people; `request_id` matches the
`X-Request-ID` header and the server log line.

| What failed | Status | code |
|---|---|---|
| request body doesn't match the schema | 422 | `invalid_request` (+ `details`: which field) |
| our checks | 400 / 401 / 404 / 413 / 415 | `empty_file`, `invalid_api_key`, `job_not_found`, `file_too_large`, `unsupported_file_type` |
| OpenAI rate limit | **429** | `llm_rate_limited`: the client should retry later |
| OpenAI rejected our key | **502** | `llm_auth_failed`: *our* config is wrong, not the request |
| OpenAI down or too slow | **503** | `llm_unavailable` |
| anything else (a bug) | 500 | `internal_error` |

The OpenAI rows matter: *"try again in a minute"* (429/503) and *"the server is misconfigured"*
(502) need different reactions, and a plain 500 hides which one it is.

A `500` **never** contains the exception text. It could hold file paths, keys or other users'
data. The details go to the server log, under the same request id. (The tests check this with a
fake bug whose message contains a password.)

## 🛠️ 6.7 Health, request ids, API key, running it

**Two health checks, two questions** ([routes/health.py](../../app/api/routes/health.py)):

| Endpoint | Question | Checks |
|---|---|---|
| `GET /health` | is the process alive? | nothing, always `200` |
| `GET /health/ready` | can it serve requests? | the vector store answers, else `503` |

A container platform (Section 19) restarts a server whose `/health` fails, and stops sending it
traffic while `/health/ready` fails. If `/health` checked OpenAI, an OpenAI outage would make it
restart every server over and over, for nothing.

**Fail fast.** Without `OPENROUTER_API_KEY`, the server refuses to start, with one clear line,
instead of failing on the first question.

**Request ids** ([main.py](../../app/api/main.py) middleware): every response carries
`X-Request-ID`, and every request is logged with it, its status and its duration. If the caller
sends an `X-Request-ID`, it is kept, so one id follows a request through several services.
Section 16 (observability) builds on this.

**API key** ([deps.py](../../app/api/deps.py)): set `API_KEY` in `.env` and every `/chat`,
`/documents` and `/jobs` request must send it in an `X-API-Key` header (`/health` stays open for
the platform). It's off by default, which is fine on `127.0.0.1`. **Set it before anyone else
can reach the server**: every answer costs you tokens. Real users, roles and per-user limits come
in Section 11 (multi-tenancy) and Section 14 (security).

```bash
uv run python -m app.cli serve              # http://127.0.0.1:8000 · docs at /docs
uv run python -m app.cli serve --reload     # restart when the code changes (development)
```

`--host 127.0.0.1` (the default) accepts requests from your computer only; `0.0.0.0` accepts them
from your network too. Only use it with `API_KEY` set.

> With `VECTOR_STORE=qdrant` and no `QDRANT_URL`, Qdrant's local folder can be opened by one
> program at a time: run the API **or** the Streamlit app, or start a Qdrant server
> (Section 3). Chroma has no such limit.

---

## 🛠️ What changed in the code

```
app/
├── api/                         ← NEW: DocuMind as an HTTP service
│   ├── main.py                  ← create_app(): lifespan, request-id middleware, routes
│   ├── schemas.py               ← every request and response body
│   ├── services.py              ← ChatService, DocumentService, build_services()
│   ├── deps.py                  ← hands routes their services · X-API-Key check
│   ├── errors.py                ← one error shape; OpenAI errors → 429 / 502 / 503
│   └── routes/
│       ├── chat.py              ← POST /chat, POST /chat/stream (SSE)
│       ├── documents.py         ← POST /documents (202 + job), GET /jobs/{id}, GET /documents
│       └── health.py            ← GET /health, GET /health/ready
├── __init__.py                  ← __version__, read from pyproject.toml
├── config.py                    ← + API_KEY, MAX_UPLOAD_MB, UPLOAD_DIR
└── cli.py                       ← + `serve` command
ui/architecture.py               ← the "🏗️ Architecture" view: + the API layers
scripts/api_client.py            ← NEW: stream an answer over HTTP, upload and poll
tests/test_api.py                ← NEW: every endpoint, offline (fake LLM, in-memory store)
pyproject.toml                   ← + fastapi[standard] (FastAPI, uvicorn, httpx, multipart)
.gitignore                       ← + data/uploads/
```

---

## ▶️ Try it

```bash
uv sync
# New settings in .env.example: copy the "API" block into your .env
# (no reset needed: ingestion didn't change)

uv run python -m app.cli serve
#   → open http://localhost:8000/docs, click POST /chat → "Try it out"
```

> **Two servers, two ports.** The API runs on **8000**; the Streamlit app (`streamlit run ...`)
> runs on **8501** and is a separate process. `localhost:8501/docs` just shows the chat page
> again, because Streamlit answers every path with its app. The API docs are on port 8000 only.
> (Section 7 makes the Streamlit UI call this API.)

> **"I don't know" with `sources: []` in /docs?** Look at the `filters` in the body you sent.
> A `source` name that isn't stored (check `GET /documents`) or a `file_type` that doesn't match
> filters out every chunk. Leave `filters` out to search everything.

In a second terminal:

```bash
uv run python scripts/api_client.py ask "How much paid leave do I get?"          # streamed
uv run python scripts/api_client.py ask "How much paid leave do I get?" --wait   # all at once
uv run python scripts/api_client.py upload data/sample/northwind_offices.csv
uv run python scripts/api_client.py documents

curl -N -X POST localhost:8000/chat/stream -H "content-type: application/json" \
     -d '{"message": "Who manages the Berlin office?", "filters": {"source": ["northwind_offices.csv"]}}'
curl -i -X POST localhost:8000/chat -H "content-type: application/json" -d '{"message": ""}'

uv run pytest -q
```

Things to notice:
- `--wait` vs streamed: the total time is about the same. What changes is **when the first word appears**.
- The `-i` request: the `422` body says exactly which field is wrong, and the `X-Request-ID` header matches `request_id`.
- Set `API_KEY=something` in `.env`, restart, and call `/chat` again. Then pass `--api-key something` to the client.
- Stop the server mid-answer (Ctrl+C in the first terminal). What does the client print?

## ✍️ Exercises

1. Add `DELETE /documents/{source}`: delete a file's chunks (add a `delete_source()` helper to
   [vectorstore.py](../../app/providers/vectorstore.py)) and its saved upload. Which status code
   should it return, and what if the file doesn't exist?
2. Add an optional `prompt_version` to `ChatRequest` (Section 5's `v1` / `v2`). Where must the
   graph be built so a request can choose it, without rebuilding it on every request?
3. Make `/chat/stream` fully async with `graph.astream(...)` and `async def`. Measure 10 parallel
   requests against the `def` version.
4. Send a comment line (`: keep-alive`) every 15 s during a long stream, so proxies don't close an
   idle connection.
5. Add a simple rate limit: at most 20 `/chat` requests per minute per API key, answering `429`
   in the error shape.
6. Write a 20-line HTML page that streams `/chat/stream` with `fetch()` and a `ReadableStream`
   reader. (Browsers' `EventSource` only sends GET requests. Why does that matter here?)

## ⏭️ Still missing

The API works, but the Streamlit app still imports the Python code directly: two front doors to
the same logic. A real product has **one backend and thin clients**.
**Next:** 07 · Chat UI, connected to the API → `git checkout 07-chat-ui`
