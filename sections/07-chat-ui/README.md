# 07 · Chat UI, connected to the API

**Where it fits:** Section 6 put DocuMind behind an HTTP API, but the Streamlit app still
imported the Python code directly. That made two front doors to the same logic, and two
places to fix every bug. This section turns the Streamlit app into a **client of the API**:
it imports nothing from `app/`, and every answer, upload and setting goes over HTTP. The
graph doesn't change. The API grows the few endpoints a real UI needs.

```mermaid
flowchart LR
    U["Streamlit app<br/>ui/streamlit_app.py<br/>port 8501"] --> C["ui/client.py<br/>one method per endpoint"]
    C -- "HTTP · SSE" --> A["FastAPI<br/>app/api · port 8000"]
    A --> G["graph + providers<br/>(Sections 1-5)"]
    style U fill:#3a3220,stroke:#D4A537
    style C fill:#3a3220,stroke:#D4A537
    style A fill:#3a3220,stroke:#D4A537
```

See what changed:

```bash
git diff 06-api 07-chat-ui --stat
git diff 06-api 07-chat-ui -- ui/ app/api/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 7.1 | Thin clients: why the UI should hold no logic | 🎓 Theory |
| 7.2 | The UI's API client: [ui/client.py](../../ui/client.py) | 🛠️ Code |
| 7.3 | What a UI needs from an API: `/info`, options, richer sources, `DELETE /documents` | 🛠️ Code |
| 7.4 | Streaming in the UI: reading Server-Sent Events | 🛠️ Code |
| 7.5 | Uploads in the UI: 202, then polling the job | 🛠️ Code |
| 7.6 | When the API fails: down, wrong key, bad option, broken mid-answer | 🛠️ Code |
| 7.7 | Testing the UI against a real API, offline | 🛠️ Code |

---

## 🎓 7.1 Thin clients

Before this section the app looked like this:

```
Streamlit app ──imports──► app/ (graph, vector store, OpenAI)      ← logic in the UI process
CLI           ──imports──► app/
FastAPI       ──imports──► app/                                     ← logic in the API process
```

Three programs held their own copy of the graph, the vector store connection and the OpenAI
client. Now:

```
Streamlit app ──HTTP──► FastAPI ──► app/      ← one backend
curl · scripts · a mobile app · Slack bot ──HTTP──┘
```

| | UI imports the code | UI calls the API |
|---|---|---|
| Where the OpenAI key lives | in every UI process | only on the server |
| A bug fix in retrieval | redeploy the UI too | redeploy the API only |
| Another front-end (mobile, Slack) | re-implement the logic | call the same endpoints |
| Scaling | UI and RAG scale together | scale the API separately (Section 19) |
| Cost | none | one HTTP hop (~1 ms locally, nothing next to an LLM call) |

**The rule:** the UI collects input and shows output. Everything else lives behind the API.
A test enforces it:

```python
def test_the_ui_imports_nothing_from_app():
    for path in (ROOT / "ui").glob("*.py"):
        ...  # parse the file; fail on any `import app...` or `from app... import`
```

## 🛠️ 7.2 The UI's API client: [ui/client.py](../../ui/client.py)

One small class, one method per endpoint. The Streamlit code never builds a URL or reads
JSON errors itself:

```python
client = api.connect()                 # DOCUMIND_API_URL, X-API-Key from .env
client.info()                          # GET    /info
client.documents()                     # GET    /documents
client.upload([(name, content), ...])  # POST   /documents  → a job
client.job(job_id)                     # GET    /jobs/{id}
client.clear()                         # DELETE /documents
client.chat_stream(body)               # POST   /chat/stream → (event, data) pairs
```

Every failure becomes one exception, `ApiError(status, code, message)`, carrying the API's own
error code and message (Section 6's error shape). If nothing answers at all, the code is
`api_unreachable`.

The client takes an `httpx.Client`. That's what makes it testable: FastAPI's `TestClient` *is*
an `httpx.Client`, so the tests hand in the real API running in-process (7.7).

Settings (in `.env`):

| Setting | Default | Meaning |
|---|---|---|
| `DOCUMIND_API_URL` | `http://127.0.0.1:8000` | Where the API runs |
| `DOCUMIND_API_KEY` | (falls back to `API_KEY`) | Sent as `X-API-Key` |

## 🛠️ 7.3 What a UI needs from an API

Moving the UI onto the API showed four gaps. Each became part of the API, available to every
client, not just this one:

| The UI needs... | Section 6 had | Section 7 adds |
|---|---|---|
| Its menus (rerankers, prompt versions...) | nothing | `GET /info`: settings, `choices`, `defaults`, prompts, the graph's shape |
| To compare retrieval techniques live | one graph for all | `ChatRequest.options`: search, reranker, transform, parent context, prompt |
| To show the retrieved passages | source names only | `SourceOut.text` and `.relevance`, `ChatResponse.queries` |
| A "Clear knowledge base" button | nothing | `DELETE /documents` → `204` |

**Menus come from the server.** The UI doesn't know which rerankers exist. It asks:

```json
GET /info
{"choices": {"reranker": ["none", "llm", "cross-encoder"],
             "rag_prompt_version": ["latest", "v1", "v2"], ...},
 "defaults": {"reranker": "llm", "query_transform": "rewrite", ...},
 "prompts": [{"version": "v1", "description": "...", "system": "...", "human": "..."}, ...],
 "graph": {"nodes": ["__start__", "route", "chat", ...], "edges": [...]}}
```

Add `prompts/rag_answer.v3.yaml` on the server and it appears in the UI's menu, with no change
to the UI. The Architecture view draws the LangGraph diagram from `graph` too.

**Per-request options, one graph per combination.** The option types are named once in
[config.py](../../app/config.py) (`RetrievalMode`, `RerankerName`, `QueryTransform`) and used
by both `Settings` and `ChatOptions`, so the two can't disagree. `ChatService.graph_for()`:

```python
overrides = {k: v for k, v in chosen.items() if v != default.get(k)}  # only real changes
if not overrides:
    return self.graph                      # the usual case: the startup graph
...
with self._lock:                           # two requests with the same new options: build once
    if key not in self._graphs:
        self._graphs[key] = self.make_graph(overrides)
```

Bad options never reach the graph: a value that isn't allowed is a `422` from the schema, an
unknown prompt version is `422 unknown_prompt_version`, and an option this server can't run
(the cross-encoder without its extra installed) is `400 option_unavailable` with the reason.
This solves Section 6's exercise 2.

**Don't offer what would fail.** `GET /info` lists the cross-encoder in `choices` only when
`sentence-transformers` is installed (`available_rerankers()` in
[reranker.py](../../app/retrieval/reranker.py) checks with `importlib.util.find_spec`, without
importing torch). So the UI's menu never shows it on a server that can't run it. The `400` stays
for other clients that send it anyway. After `uv sync --extra rerank`, restart the API and it
appears in the menu.

**A bad option fails before the stream.** `ChatService.stream()` resolves the graph first and
only then returns the event generator. If the check ran inside the generator, the `200` would
already be sent and the error could only travel as an `error` event.

## 🛠️ 7.4 Streaming in the UI

The UI reads the same Server-Sent Events as `scripts/api_client.py`:

```python
for event, data in client.chat_stream(body):
    if event == "step":
        step.caption(next_step(data["node"], data))   # "🔎 Searching the documents…"
    elif event == "token":
        text += data["text"]
        text_box.markdown(text + " ▌")
    elif event == "done":
        result = data                                  # answer, citations, sources, queries
    elif event == "error":
        raise api.ApiError(None, data["code"], data["message"])
```

The `route` step now says which way it went (`{"node": "route", "route": "chat"}`), so the UI
can show "💬 Replying…" or "🔎 Searching…" without knowing how the router works.

The request carries everything the UI used to keep in Python objects:

```json
{"message": "And sick leave?",
 "history": [{"role": "user", "content": "PTO?"}, {"role": "assistant", "content": "24 days."}],
 "filters": {"source": ["northwind_employee_handbook.md"]},
 "options": {"reranker": "llm", "query_transform": "hyde", "rag_prompt_version": "latest", ...}}
```

The API is stateless: the UI sends the conversation with every message. (Section 8 keeps
conversations on the server instead.)

## 🛠️ 7.5 Uploads in the UI

```python
job = client.upload(files)                       # 202: answers at once
while job["status"] in ("queued", "running"):
    status.update(label=f"Loading, chunking and embedding… ({job['status']})")
    time.sleep(0.5)
    job = client.job(job["id"])                  # poll
```

The UI shows `✓ 33 chunks from 5 file(s)` and a warning for each file whose `error` is set.
With no files selected, **Process Documents** uploads the sample documents through the same
endpoint. The upload limit is the API's (`MAX_UPLOAD_MB`): a bigger file gets the API's `413`
message.

## 🛠️ 7.6 When the API fails

A UI on an API has new ways to fail, and each gets a clear message instead of a traceback:

| What happened | What the UI shows |
|---|---|
| The API isn't running | "Can't reach the DocuMind API at `http://127.0.0.1:8000`", plus the command to start it |
| `API_KEY` set on the server, not in the UI | "The API wants an API key", plus what to set |
| A bad option, a file too large | The API's own message (`422`, `413`...) |
| A failure halfway through an answer | The `error` event's message, in the chat |
| The connection drops mid-answer | "The answer was cut off. Try again." |

Error notes stay on screen but are not sent back as `history`: the model never sees them.

## 🛠️ 7.7 Testing the UI against a real API, offline

[tests/test_ui.py](../../tests/test_ui.py) runs the real Streamlit script (`AppTest`) against
the real FastAPI app, started in-process with a fake LLM and an in-memory store:

```python
server = TestClient(create_app(services))          # the API, in-process
monkeypatch.setattr(api, "connect", lambda settings=None: api.DocuMindClient(server))
app = AppTest.from_file(APP).run()                  # the UI
app.chat_input[0].set_value("How much paid leave do I get?").run()
```

The whole path runs: UI → `ui/client.py` → HTTP → routes → services → graph. No network, no
OpenAI. The tests cover the API being down, a missing key, streaming, citations, options reaching
the server, uploads with polling, clearing, a failure mid-answer, and the no-imports rule.

---

## 🛠️ What changed in the code

```
ui/
├── client.py                    ← NEW: DocuMindClient, ApiError, SSE parsing, connect()
├── streamlit_app.py             ← every action is an HTTP call · no imports from app/
└── architecture.py              ← drawn from GET /info · "two programs, one HTTP boundary"
app/
├── config.py                    ← RetrievalMode · RerankerName · QueryTransform, named once
└── api/
    ├── schemas.py               ← + ChatOptions · SourceOut.text/.relevance · queries · ServerInfo
    ├── services.py              ← graph_for(options) · clear() · server_info()
    ├── deps.py                  ← + ServicesDep
    ├── main.py                  ← + the info router
    └── routes/
        ├── info.py              ← NEW: GET /info
        ├── documents.py         ← + DELETE /documents
        └── chat.py              ← a bad option fails before the stream starts
tests/test_api.py                ← + /info, options, DELETE /documents, sources' text
tests/test_ui.py                 ← the UI against the real API, in-process
.env.example                     ← + DOCUMIND_API_URL
```

---

## ▶️ Try it

```bash
uv sync
# New setting in .env.example: copy the "UI" block into your .env (the default works locally)
```

Two terminals:

```bash
uv run python -m app.cli serve                 # 1. the API      → http://localhost:8000/docs
uv run streamlit run ui/streamlit_app.py       # 2. the UI       → http://localhost:8501
```

> **Start the API first.** Without it the app shows "Can't reach the DocuMind API" and the
> command to run. Start `serve`, then refresh the page.

> With `VECTOR_STORE=qdrant` and no `QDRANT_URL`, Qdrant's local folder can be opened by one
> program at a time. Since this section only the API opens it, so the old "run the API **or**
> the UI" limit is gone.

Things to notice:
- Watch the `serve` terminal while you chat: every click in the UI is a logged request
  (`GET /info`, `GET /documents`, `POST /chat/stream`...), each with its request id.
- Pick **Query transform → hyde** in Settings and ask a question. The first answer is a bit
  slower (the API builds a graph for those options), the next ones aren't.
- Stop the API (Ctrl+C) and click anything in the UI. Start it again and refresh.
- Set `API_KEY=s3cret` in `.env` and restart only the API. What does the UI say? Restart the UI too.
- Open http://localhost:8000/docs and try `GET /info`: that's everything the UI knows.

```bash
uv run pytest -q
```

## ✍️ Exercises

1. Show each file's chunk count in the sidebar (`GET /documents` already returns it).
2. Add a 🗑️ next to each file that deletes only that file: an API endpoint
   `DELETE /documents/{source}` first (Section 6's exercise 1), then the button.
3. Add a "Stop" button that ends a long answer: close the HTTP stream. What does the server do
   when the client disappears mid-stream?
4. Retry `api_unreachable` once after a second before showing the error. When is retrying a
   *bad* idea? (Hint: a `POST /documents` that may have worked.)
5. Cache `GET /info` for 30 seconds with `st.cache_data(ttl=30)`. How many requests does one
   click make before and after? (Watch the `serve` log.)
6. Write a second client, a 30-line command-line chat, using only `ui/client.py`. It needs no
   change to the API.

## ⏭️ Still missing

The UI sends the whole conversation with every message, and forgets it on a page refresh. A
follow-up like "What about its pricing?" is searched for word for word. The next section keeps
conversations on the server and turns follow-ups into standalone questions.
**Next:** 08 · Conversational memory and context engineering → `git checkout 08-memory`
