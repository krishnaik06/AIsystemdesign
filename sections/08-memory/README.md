# 08 · Conversational memory and context engineering

**Where it fits:** Since Section 1 the chatbot has remembered the conversation, but the
*client* kept it: the CLI in a Python list, the UI in its session state, sent in full with every
request. Refresh the page and it was gone. This section moves memory to the **server**. Each
conversation is a **session**, stored in SQLite, Redis or Postgres. The client sends only the
new message and a `session_id`. A long conversation is **summarized**, and every prompt gets a
deliberate **context window**: a summary of the older messages, then the latest ones word for
word, within a token budget.

This is the end of Part 3: tag **`v0.3`**, a full-stack chatbot with an API, a UI and memory.

```mermaid
flowchart LR
    C["client<br/>message + session_id"] --> L["load the session"]
    L --> W["context window<br/>summary + latest messages<br/>within HISTORY_MAX_TOKENS"]
    W --> G["graph (unchanged)<br/>route · rewrite · retrieve · generate"]
    G --> S["save the turn"]
    S -. "after the response" .-> Z["summarize<br/>(only when long)"]
    L & S & Z --- DB[("session store<br/>memory · sqlite<br/>redis · postgres")]
    style L fill:#3a3220,stroke:#D4A537
    style W fill:#3a3220,stroke:#D4A537
    style S fill:#3a3220,stroke:#D4A537
    style Z fill:#3a3220,stroke:#D4A537
    style DB fill:#3a3220,stroke:#D4A537
```

See what changed:

```bash
git diff 07-chat-ui 08-memory --stat
git diff 07-chat-ui 08-memory -- app/memory/ app/api/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 8.1 | Short-term vs long-term memory | 🎓 Theory |
| 8.2 | Sessions: the server keeps the conversation (`/sessions`) | 🛠️ Code |
| 8.3 | Four session stores, one interface: memory, SQLite, Redis, Postgres | 🛠️ Code |
| 8.4 | Context engineering: what goes into the prompt, in what order, within what budget | 🎓 + 🛠️ |
| 8.5 | Summarizing long conversations, after the answer | 🛠️ Code |
| 8.6 | Follow-up questions: the rewrite step reads the session | 🛠️ Code |
| 8.7 | Memory in the UI and the CLI | 🛠️ Code |
| 8.8 | Testing memory: one contract, four stores | 🛠️ Code |

---

## 🎓 8.1 Short-term vs long-term memory

An LLM remembers nothing between calls. Every call is a fresh prompt, so "memory" means
**choosing what to put back into the prompt**.

| | Short-term memory (this section) | Long-term memory |
|---|---|---|
| What | This conversation: its messages and a summary | Facts about the user, across conversations ("I work part-time in Berlin") |
| Lifetime | One session (Redis: until the TTL) | Months, until the user changes or deletes it |
| Stored as | The transcript + a running summary | Extracted facts, often embedded and retrieved like documents |
| Written | Every turn, automatically | Selectively: an LLM decides what is worth keeping |
| Risks | Prompts grow too long | Wrong or stale facts, privacy, "why does it know that?" |

DocuMind builds short-term memory. Long-term memory is a second retrieval problem (store facts,
retrieve the relevant ones per question) with sharper privacy questions: who can see a fact,
how a user deletes it, what happens when it is wrong. Exercise 5 sketches it.

## 🛠️ 8.2 Sessions: the server keeps the conversation

Section 6 made the API **stateless**: the client sent the whole conversation with each message.
That still works (`history` is still accepted). Section 8 adds the stateful way:

```bash
POST   /sessions                → 201 {"id": "Q2x...", "title": "", ...}
POST   /chat/stream             {"message": "How many days of PTO?", "session_id": "Q2x..."}
POST   /chat/stream             {"message": "Can I carry them over?", "session_id": "Q2x..."}
GET    /sessions                → the latest conversations, newest first (the UI's sidebar)
GET    /sessions/{id}           → every message + "memory": what the next prompt will get
DELETE /sessions/{id}           → 204
```

| | `history` (stateless) | `session_id` (stateful) |
|---|---|---|
| Request size | grows with every turn | one message |
| Survives a page refresh | no (unless the client stores it) | yes |
| Another device, the CLI, an agent can continue it | no | yes: same id, same store |
| The server decides what the LLM sees | no: it gets what it's sent | yes: summary + window (8.4) |
| Scaling | any server can answer | any server can answer **if the store is shared** (Redis, Postgres) |

How `ChatService` uses it ([services.py](../../app/api/services.py)):

```python
def history(self, request):
    if request.session_id is None:
        return [...request.history...]                    # Section 6: sent by the client
    if request.history:
        raise ApiError(422, "history_and_session", ...)    # one source of truth
    return self.memory.history(self.session(request.session_id))   # 404 session_not_found
```

The turn is saved **only when the answer is complete**: a failed stream isn't remembered, so the
next question never sees half an answer. Both checks (`404`, `422`) run before the stream starts,
so they are real HTTP errors, not `error` events (Section 7's rule).

**Ids are secrets.** `secrets.token_urlsafe(16)`: whoever knows the id can read the
conversation. There are no user accounts yet; Section 11 ties sessions to users.

## 🛠️ 8.3 Four session stores, one interface

[app/memory/store.py](../../app/memory/store.py): `SessionStore` has six small methods
(`create`, `get`, `append`, `set_summary`, `list`, `delete`), and `get_session_store(settings)` is
the only place that knows which backend runs. The same pattern as the vector stores in Section 3.

| `SESSION_STORE` | Kept in | Survives a restart | Shared by several API servers | Setup |
|---|---|---|---|---|
| `memory` | the server's RAM | no | no | none (tests) |
| `sqlite` *(default)* | `storage/sessions.db` | yes | no (one machine) | none |
| `redis` | a Redis server | yes, until the TTL | yes | `docker compose up -d redis` + `uv sync --extra redis` |
| `postgres` | a Postgres server | yes | yes | `docker compose up -d postgres` + `uv sync --extra postgres` |

**How each one stores a session:**

- **SQLite and Postgres** share the same SQL (`SqlSessionStore`): a `documind_sessions` table
  (title, times, summary) and a `documind_messages` table (one row per message, in order). Only
  the placeholder differs (`?` vs `%s`). One connection behind a lock is fine for one server; a
  busy deployment uses a connection pool.
- **Redis** keeps a hash per session, a list of messages, and a sorted set of ids by last use.
  Every write renews the **TTL** (`SESSION_TTL_DAYS`): conversations nobody touches disappear on
  their own, with no cleanup job.

**Which one when?** SQLite for one machine. Redis when several API servers must share
conversations and old ones should expire (the usual choice for chat). Postgres when
conversations are records you keep, query and back up with the rest of the company's data.

**The transcript is never rewritten.** The summary sits *beside* the messages
(`summarized` = how many leading messages it covers). So the UI can always show the whole
conversation; only what goes into the *prompt* shrinks.

## 🎓 + 🛠️ 8.4 Context engineering

The prompt is a budget. Every token costs money and latency, and a model attends less well to
the middle of a long prompt. *Context engineering* is deciding what goes in, in what order, and
how much. For one DocuMind answer:

```
1. system instructions            prompts/rag_answer.v2.yaml         fixed
2. summary of older messages      one system message                 ~150 words, if any
3. latest messages, word for word as many as fit HISTORY_MAX_TOKENS  newest last
4. retrieved passages             top_k chunks                       TOP_K × CHUNK_SIZE
5. the question                                                      last: closest to the answer
```

The **order** follows what the model needs: background first (2), what a follow-up refers to
right before the question (3), evidence and question last (4, 5).

[app/memory/context.py](../../app/memory/context.py) builds 2 and 3 with LangChain's
`trim_messages`:

```python
summary = [SystemMessage(SUMMARY_INTRO + session.summary)] if session.summary else []
latest = to_messages(session.messages[session.summarized:])
return trim_messages(
    summary + latest,
    max_tokens=max_tokens,          # HISTORY_MAX_TOKENS (1500)
    strategy="last",                # drop the OLDEST first
    token_counter=count_tokens,     # ~4 characters per token: fast, close enough for a budget
    include_system=True,            # the summary always stays
    start_on="human",               # never start with an answer whose question was dropped
)
```

| Setting | Default | Meaning |
|---|---|---|
| `HISTORY_MAX_TOKENS` | `1500` | The conversation's share of each prompt |
| `SUMMARIZE_AFTER` | `10` | More unsummarized messages than this → summarize |
| `KEEP_RECENT` | `4` | Always sent word for word, never summarized yet |

**Why not just "the last N messages"?** (Sections 1-7 kept the last 10.) Ten one-line messages and
ten pasted log files are very different prompts. A token budget is what the model and the bill
actually see. `recent()` in [generator.py](../../app/generation/generator.py) still caps
stateless `history` at 10 messages, and now always keeps a leading summary.

## 🛠️ 8.5 Summarizing long conversations, after the answer

Trimming alone forgets: once a message falls out of the budget, it's gone from the prompt. A
**running summary** keeps the gist. [ConversationMemory.compact()](../../app/memory/conversation.py):

```python
if self.unsummarized(session) <= self.summarize_after:
    return False                                       # short: nothing to do
upto = len(session.messages) - self.keep_recent        # keep the latest word for word
older = to_messages(session.messages[session.summarized:upto])
summary = summarize_conversation(self.llm, session.summary, older)   # old summary + new messages
self.store.set_summary(session_id, summary, upto)
```

With the defaults: after the 6th question (12 messages, 12 > 10), the first 8 messages become the
summary and the last 4 stay. Each later summary **builds on the previous one**, so the cost of a
summary stays small however long the conversation gets.

The prompt is a file like the others, [prompts/summary.v1.yaml](../../prompts/summary.v1.yaml): keep
topics, facts, numbers, names and what the user said about themselves; drop small talk; at most
150 words.

**When does it run?** After the response is sent, as a background task:

```python
background.add_task(service.compact, body)                                  # POST /chat
StreamingResponse(events(), background=BackgroundTask(service.compact, body))  # /chat/stream
```

The user never waits for a summary. If it fails (OpenAI hiccup), it's logged and the next turn
tries again; nothing is lost, because the transcript is complete.

## 🛠️ 8.6 Follow-up questions: the rewrite step reads the session

"Can I carry them over?" is a bad search query: *them* matches nothing. Section 4's `rewrite`
transform (the default `QUERY_TRANSFORM`) turns it into a standalone question using the
history. Now that history comes from the session (summary included), so it works across page
refreshes, devices and the CLI:

```
🧑 How many days of PTO do I get?
🤖 Every full-time employee receives 24 days of paid leave per calendar year [1].
🧑 Can I carry them over?
   🔎 Searched for: "Can unused paid leave days be carried over to the next year?"
```

The UI shows the rewritten query under each answer. With `QUERY_TRANSFORM=none` the follow-up is
searched word for word: try it and compare. The router and the answer prompt get the same window,
so "and for part-timers?" is understood when routing and when answering, too.

The graph itself doesn't change in this section: memory lives *around* it. The graph still
receives `question` + `history`; what changed is where `history` comes from and how it's chosen.

## 🛠️ 8.7 Memory in the UI and the CLI

**UI** ([ui/streamlit_app.py](../../ui/streamlit_app.py)):
- **Conversations** in the sidebar (`GET /sessions`): click one to reopen it, ➕ to start a new
  one, 🗑️ to delete the current one.
- The first question creates the session (`POST /sessions`); every request then sends only
  `message` + `session_id`.
- The session id is in the URL (`?session=...`): a page refresh reopens the conversation.
- **🧠 Memory** view ([ui/memory_view.py](../../ui/memory_view.py)): messages stored, how many the
  summary covers, the summary itself, the window sent word for word, and the token budget used.

**CLI** ([app/cli.py](../../app/cli.py)): `chat` uses the same `ConversationMemory` and the same
store as the API.

```bash
uv run python -m app.cli chat --trace          # 🧠 memory → 6 messages stored · summary covers 0 · ...
uv run python -m app.cli sessions              # saved conversations, newest first
uv run python -m app.cli sessions <id>         # one: its summary and window
uv run python -m app.cli chat --session <id>   # carry on where you left off
```

A conversation started in the CLI shows up in the UI's sidebar (same `SESSION_STORE`), and the
other way round.

## 🛠️ 8.8 Testing memory: one contract, four stores

[tests/test_memory.py](../../tests/test_memory.py) runs the **same tests against every store**:

```python
STORES = {
    "memory": InMemorySessionStore,
    "sqlite": lambda: SqliteSessionStore(sqlite3.connect(":memory:", ...)),
    "redis": lambda: RedisSessionStore(fakeredis.FakeRedis(decode_responses=True), 3600),
    "postgres": postgres_store,   # skipped unless TEST_POSTGRES_URL is set
}

@pytest.fixture(params=list(STORES))
def store(request): ...
```

Order, titles, summaries, listing, deleting, unknown ids: if a new backend passes these, the rest
of the app works with it. Redis is faked with `fakeredis` (no server). To run against a real
Postgres:

```bash
docker run -d --rm -p 55432:5432 -e POSTGRES_PASSWORD=pw postgres:17
TEST_POSTGRES_URL=postgresql://postgres:pw@localhost:55432/postgres uv run pytest tests/test_memory.py
```

Also tested: the window (summary first, oldest dropped first, never starting on an answer),
summarizing (only when long, building on the last summary), the API (`/sessions`, the history
reaching the graph, `404`, `422`, a failed turn not saved, the background summary) and the UI
(sidebar, reopening, the URL, deleting, the Memory view).

---

## 🛠️ What changed in the code

```
app/memory/                      ← NEW
├── store.py                     ← SessionStore: memory · sqlite · redis · postgres + the factory
├── context.py                   ← the context window: summary + latest messages, in budget
└── conversation.py              ← ConversationMemory: load · history · remember · compact
prompts/summary.v1.yaml          ← NEW: the running-summary prompt
app/
├── config.py                    ← + SESSION_STORE · HISTORY_MAX_TOKENS · SUMMARIZE_AFTER ...
├── generation/generator.py      ← + summarize_conversation() · recent() keeps the summary
├── cli.py                       ← chat is saved and resumable · + sessions
└── api/
    ├── schemas.py               ← + session_id · NewSession · SessionDetail · MemoryOut
    ├── services.py              ← ChatService remembers · + SessionService
    ├── routes/sessions.py       ← NEW: /sessions
    ├── routes/chat.py           ← summarize in a background task, after the response
    └── routes/health.py         ← /health/ready checks the session store too
ui/
├── client.py                    ← + create_session · sessions · session · delete_session
├── streamlit_app.py             ← conversations sidebar · session_id · ?session= in the URL
├── memory_view.py               ← NEW: 🧠 what the model remembers
└── architecture.py              ← Section 8 · memory around every answer
tests/test_memory.py             ← NEW: one contract for every store · window · summaries
docker-compose.yml               ← + redis · postgres
pyproject.toml                   ← v0.3.0 · extras redis, postgres · dev: fakeredis
```

---

## ▶️ Try it

```bash
uv sync
# New settings in .env.example: copy the "Memory" block into your .env (the defaults work)
```

```bash
uv run python -m app.cli serve                 # 1. the API      → http://localhost:8000/docs
uv run streamlit run ui/streamlit_app.py       # 2. the UI       → http://localhost:8501
```

To watch summarizing happen quickly, set `SUMMARIZE_AFTER=4` and `KEEP_RECENT=2` in `.env`,
restart the API, ask three questions, and open **🧠 Memory**.

Things to notice:
- Ask "How many days of PTO do I get?", then "Can I carry them over?". Look at **Searched for**.
- Refresh the page: the conversation is still there (it's in the URL and on the server).
- Restart the API: still there (SQLite). Now try `SESSION_STORE=memory`: gone.
- Start a conversation in the UI, then `uv run python -m app.cli sessions` and
  `uv run python -m app.cli chat --session <id>`: carry it on in the terminal.
- In `/docs`, `GET /sessions/{id}` shows `memory.window_tokens` growing, then dropping after a
  summary.

With Redis:

```bash
docker compose up -d redis
uv sync --extra redis
# .env: SESSION_STORE=redis
docker compose exec redis redis-cli KEYS 'documind:*'
docker compose exec redis redis-cli TTL documind:session:<id>      # ~2592000 s = 30 days
```

```bash
uv run pytest -q
```

## ✍️ Exercises

1. Count tokens exactly: replace `count_tokens_approximately` with `llm.get_num_tokens_from_messages`
   (tiktoken). How far off was the estimate for English? For code? For another language?
2. Store each answer's sources with the message, so a reopened conversation shows its citations
   again (`StoredMessage` + the tables + the UI).
3. Add `PATCH /sessions/{id}` to rename a conversation, and a ✏️ button in the sidebar.
4. Make Redis's TTL a sliding window for *reads* too: should opening a conversation keep it alive?
5. Long-term memory, sketched: after each turn, ask the LLM "Did the user state a lasting fact
   about themselves?" and keep those facts in a `user_facts` table. Put the relevant ones in the
   prompt. What could go wrong? (Wrong facts, other users' facts, deleting them.)
6. Run two API servers on ports 8000 and 8001 with `SESSION_STORE=sqlite`, then with `redis`.
   Send turns of one conversation to both. What breaks with SQLite on two machines, and why does
   Redis fix it?

## 🏷️ v0.3

This branch is tagged `v0.3`: Part 3 is done. DocuMind is an API (Section 6) with a UI on top
(Section 7) and conversations that persist, summarize and stay within budget (Section 8).

```bash
git checkout v0.3
```

## ⏭️ Still missing

The graph is still a fixed pipeline: every document question is searched once, the same way,
in the same vector store. It can't decide to search again, look elsewhere, or call a tool. Part 4
makes it an agent.
**Next:** 09 · Agentic RAG → `git checkout 09-agentic-rag`
