# 16 · Observability

**What's missing:** Section 15 measured DocuMind, but only in reports you run by hand and in
one response at a time. In production nobody runs `evals.perf`. When p95 latency doubles
at 3 a.m., nobody is told. When a user says "the answer about client dinners was wrong",
nobody can find that answer, the prompt it was built from, or why.

This section makes every request **visible**, after the fact and as it happens. One id
ties it all together:

```mermaid
flowchart LR
    R["request<br/>X-Request-ID"] --> L["logs<br/>JSON lines"]
    R --> T["trace<br/>LangSmith · OpenTelemetry"]
    R --> M["metrics<br/>GET /metrics"]
    R --> A["answer<br/>+ request_id"]
    A --> F["👍 / 👎<br/>POST /feedback"]
    F --> E["evals/feedback.py<br/>→ golden set"]
    T --> J["Jaeger · Cloud Trace"]
    M --> P["Prometheus → Grafana<br/>alerts"]
    style L fill:#3a3220,stroke:#D4A537
    style T fill:#3a3220,stroke:#D4A537
    style M fill:#3a3220,stroke:#D4A537
    style F fill:#3a3220,stroke:#D4A537
```

```bash
git diff 15-performance 16-observability --stat
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 16.1 | Logs vs metrics vs traces, and why LLM apps need tracing | 🎓 Theory |
| 16.2 | Structured logs and one request id everywhere | 🛠️ Code |
| 16.3 | Tracing with LangSmith: every prompt and reply | 🛠️ Code |
| 16.4 | Tracing with OpenTelemetry: spans from LangChain callbacks, to Jaeger | 🛠️ Code |
| 16.5 | Metrics with Prometheus, dashboards with Grafana, alert rules | 🛠️ Code |
| 16.6 | On Google Cloud: Cloud Logging, Cloud Trace, Cloud Monitoring alerts | 🛠️ Code |
| 16.7 | 👍/👎: feedback stored, sent to the trace, turned into test cases | 🛠️ Code |

---

## 🎓 16.1 Logs vs metrics vs traces

Three ways to see a running system. Each one answers a question the others can't:

| | Answers | Example | Cost |
|---|---|---|---|
| **Logs** | *What happened?* One line per event, with details | `answer route=documents ms=5838 cost_usd=0.000548` | grows with traffic; kept days |
| **Metrics** | *How often? How fast? Getting worse?* Numbers over time | p95 = 7.7 s, 0% errors, $0.006 | tiny, fixed; kept months; **alerts** use them |
| **Traces** | *Where did the time of THIS request go?* A tree of timed steps | `rerank 2.2 s` inside `POST /chat 11.6 s` | per request; usually sampled |

**Why an LLM app needs traces more than most:** a normal web request is one database
query you can read in the code. One DocuMind answer can be **five model calls**, two
searches, a retry and a web search (the trace in 16.4). Their prompts are built at run time from the
retrieved passages. When an answer is wrong, the question is never "which line of code?"
but "**what did the model see?**". Only a trace keeps that.

## 🛠️ 16.2 Structured logs and one request id everywhere

`app/observability/logs.py`. `LOG_FORMAT=json` writes one JSON object per line. Real
lines from this section's run:

```json
{"time": "2026-12-16T08:21:26.280+00:00", "severity": "INFO", "logger": "documind.answers",
 "message": "answer", "request_id": "29fbcdab7a60", "user": "-",
 "trace_id": "8538ab0c1f4918fa42f79fb1b9b81c0d", "span_id": "e7fa6b1b3a29eba0",
 "route": "documents", "cache": "miss", "model": "gpt-4o-mini", "answerable": true,
 "sources": 1, "ms": 5838, "input_tokens": 2977, "output_tokens": 169,
 "cost_usd": 0.000548, "question": {"chars": 28}}
{"time": "2026-12-16T08:21:26.285+00:00", "severity": "INFO", "logger": "documind.api",
 "message": "POST /chat 200 5853ms", "request_id": "29fbcdab7a60", ...
 "trace_id": "8538ab0c1f4918fa42f79fb1b9b81c0d", "route": "/chat", "status": 200, "ms": 5853}
```

- **Fields, not sentences:** a log platform can filter `cost_usd > 0.001` or
  `request_id = "29fbcdab7a60"` without parsing text.
- **One id, set once:** the API middleware puts the request id in a `contextvar`. Every
  log line written while that request runs, in any module and in the worker thread
  FastAPI uses, gets it for free. Nobody passes ids around. The caller's own
  `X-Request-ID` is kept, so the UI and the API share one id.
- **The trace id is in every line too.** On Google Cloud the field
  `logging.googleapis.com/trace` makes Cloud Logging show the line under its trace.
- **No content by default:** questions are personal data. The log says
  `"question": {"chars": 28}`; `LOG_CONTENT=true` adds the text, for your own machine only.
- `LOG_FORMAT=text` (the default) stays readable in a terminal:
  `INFO   documind.api  [29fbcdab7a60] POST /chat 200 5853ms  user=- route=/chat status=200 ms=5853`.

## 🛠️ 16.3 Tracing with LangSmith

`TRACING=langsmith` (needs `LANGSMITH_API_KEY`). `app/observability/tracing.py` gives
each graph run a `LangChainTracer`, plus a config that labels the run:

```python
{"callbacks": [tracker, tracer], "run_id": uuid4(), "run_name": "DocuMind chat",
 "metadata": {"request_id": "...", "user_id": "...", "session_id": "..."},
 "tags": ["documind"]}
```

**We choose the `run_id`** and keep it with the answer, so a 👍/👎 that comes later can be
attached to the right trace (16.7). We pass the tracer explicitly rather than setting
`LANGSMITH_TRACING=true`, so the settings stay the one switch and tests never send
anything. Read back from LangSmith after the live run:

```
67e9b52e36ad  DocuMind chat  success   9.0s  request_id=67e9b52e36ad  3268 tokens  [user_score 1]
7ef4e0fa405f  DocuMind chat  success  11.6s  request_id=7ef4e0fa405f  4949 tokens  [user_score 0, "missing the per-person limit"]
a2d0360ce628  DocuMind chat  success   0.0s  request_id=a2d0360ce628     0 tokens  (a cache hit)
```

LangSmith shows the **full prompts and replies** of every step. That is what you want
for debugging, and also a data question: the passages and questions leave your servers.

## 🛠️ 16.4 Tracing with OpenTelemetry, to Jaeger

`TRACING=otel`. OpenTelemetry is the open standard: the same spans go to Jaeger on your
machine, Grafana Tempo, Datadog, or Google Cloud Trace. Only the exporter changes.

- The **middleware** opens the root span `POST /chat`, continuing the caller's trace if it
  sent a `traceparent` header.
- `OtelCallback`, a LangChain callback like Section 15's tracker, turns runs into spans:
  the graph, each node, each retrieval, each model call. Model spans carry the GenAI
  conventions: `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `output_tokens`.
- Spans are batched and sent in the background, never inside the request.

The 👎 answer from the live run, read back from Jaeger (24 spans):

```
POST /chat                        11622 ms
  documind.graph                  11611 ms  route=documents
    node route                      996 ms
      chat gpt-4o-mini              992 ms  in 318 · out 1
    node retrieve                   375 ms  20 documents
    node rerank                    2200 ms
      chat gpt-4o-mini             2197 ms  in 1528 · out 100
    node grade                        1 ms
    node retry                     1086 ms
      chat gpt-4o-mini             1083 ms  in 110 · out 9
    node retrieve                   971 ms  20 documents
    node rerank                    1733 ms
      chat gpt-4o-mini             1730 ms  in 1509 · out 100
    node grade                        1 ms
    node web_search                2330 ms
    node generate                  1906 ms
      chat gpt-4o-mini             1902 ms  in 1185 · out 89
```

**The trace explains the 👎.** The handbook has no rule for client dinners. Grading
found no relevant passage, the retry found none either, and the web search answered
with a US tax rule ("client meals are 50% deductible"). The right answer was "I don't
know". No log line would have shown that path.

## 🛠️ 16.5 Metrics, dashboards and alerts

`app/observability/metrics.py`, served at `GET /metrics` in Prometheus' text format:

| Metric | Type | Labels |
|---|---|---|
| `documind_requests_total` | counter | method, **route template**, status |
| `documind_request_seconds` | histogram | route (streams: time to first byte) |
| `documind_answers_total` | counter | route, cache, model |
| `documind_node_seconds` | histogram | node |
| `documind_llm_tokens_total` / `documind_llm_cost_usd_total` | counter | model (and kind) |
| `documind_errors_total` | counter | error code (also errors inside a stream) |
| `documind_blocked_total`, `documind_output_warnings_total`, `documind_feedback_total` | counter | reason, score |

**Labels must have few values.** Each combination is its own time series. So the route is
the template `/sessions/{session_id}`, never the real path, and there is never a user id
(that's the ledger's job, Section 15). A test checks this.

`docker compose up -d prometheus grafana jaeger` starts the stack:

- **Prometheus** (`localhost:9090`) scrapes the API every 15 s and evaluates
  `observability/alerts.yml`: `SlowAnswers` (p95 over 8 s), `HighErrorRate` (over 5%,
  stream errors included), `CostSpike` (over $1 per hour), `ManyThumbsDown`.
- **Grafana** (`localhost:3000`) is provisioned with the Prometheus data source and the
  **DocuMind** dashboard: requests, p95, error rate, cost per hour, p50/p95/p99, time per
  node, tokens per minute, cost by model, cache hits, errors by code, feedback.
- **Jaeger** (`localhost:16686`) receives the OpenTelemetry spans on port 4318.

Measured after 16 golden-set questions (4 at a time, 4 of them repeats):

```
p95 /chat time      7.7 s     histogram_quantile(0.95, ...)
answers             miss 9.5 · exact 3.6   increase over 10 min (Prometheus extrapolates)
cost                $0.0059
alert rules         SlowAnswers, HighErrorRate, CostSpike, ManyThumbsDown: ok, inactive
```

**Alert on what users feel** (slow, failing, a surprise bill), not on every number. A
noisy alert gets ignored, and then the real one is ignored too.

## 🛠️ 16.6 On Google Cloud

Cloud Run already measures every request (`run.googleapis.com/request_latencies`,
`request_count`) and collects everything a container writes to stdout. So:

- **Cloud Logging:** `LOG_FORMAT=json` is enough. `severity` becomes the level, the
  extras become fields, and `GOOGLE_CLOUD_PROJECT` adds the trace link to each line.
- **Cloud Trace:** `TRACING=otel OTEL_EXPORTER=gcp` (`uv sync --extra gcp`), with the
  `roles/cloudtrace.agent` role on the service account.
- **Cloud Monitoring:** `observability/gcp/` holds two alert policies (p95 over 8 s, 5xx
  over 5%), and a log-based metric that sums `cost_usd` from the `answer` lines.
  `observability/gcp/setup.sh` has the `gcloud` commands.

These files are written for the Section 19 deployment and haven't been applied to a
project yet: read them, set `PROJECT`, then run them.

## 🛠️ 16.7 👍/👎, stored for later evals

Every answer now has a `request_id`. `app/observability/feedback.py` keeps the question,
answer, route, model and cited sources under it, for `FEEDBACK_KEEP_DAYS` (30). Then
ungraded answers are deleted and graded ones stay.

- The UI shows `st.feedback("thumbs")` under each answer → `POST /feedback`.
- Only the user who got the answer may grade it. Anyone else gets the same 404 as for an
  id that doesn't exist. Grading again replaces the first grade.
- With `TRACING=langsmith` the score goes to the answer's run: `user_score` 0 or 1, with
  the comment.

```
$ uv run python -m app.cli feedback
Feedback since 2026-11-16 · ... · 21 answers kept · 1 👍 · 1 👎

👍 2026-12-16T08:19  67e9b52e36ad  local  documents · gpt-4o-mini
   Q: How many days of paid leave do I get?
   A: Every full-time employee receives 24 days of paid leave per calendar year [1].
👎 2026-12-16T08:19  7ef4e0fa405f  local  documents · gpt-4o-mini
   Q: What is the expense limit for client dinners?
   A: Client meals are 50% deductible in 2026 [2][3][4].
   💬 missing the per-person limit
```

`uv run python -m evals.feedback` turns the 👎 into **candidate golden questions**, with
the bad answer and the comment as `//` comments for the reviewer:

```
// 👎 2026-12-16T08:19:51+00:00 · request 7ef4e0fa405f · gpt-4o-mini
// answer: "Client meals are 50% deductible in 2026 [2][3][4]."
// comment: "missing the per-person limit"
{"id": "fb-what-is-the-expense-limit", "question": "What is the expense limit for client dinners?",
 "kind": "feedback", "sources": ["https://beancount.io/...", "https://pro.bloombergtax.com/...", ...]}
```

The reviewer sees that the sources are web pages, checks the trace (16.4), and writes
the right test: `"answerable": false`. Section 13's golden set was what *we* thought
users would ask; this is what they did ask, and what DocuMind got wrong.

---

## What changed

| File | Change |
|---|---|
| `app/observability/` | **new:** `logs.py` (JSON logs, request id), `metrics.py` (Prometheus), `tracing.py` (LangSmith tracer, `OtelCallback`), `feedback.py` (FeedbackStore), `observer.py` (one object for the services) |
| `app/api/main.py` | middleware: request id contextvar, root span, metrics by route template, one log line; `GET /metrics`; logging set up at startup |
| `app/api/routes/feedback.py` | **new:** `POST /feedback` |
| `app/api/services.py`, `schemas.py` | `request_id` in every answer; the graph config with tracers and labels; `answer` log, metrics, answer kept; `/info` shows the settings |
| `app/api/errors.py`, `routes/chat.py` | `documind_errors_total{code}`, also for errors inside a stream |
| `app/usage/tracker.py` | tokens per model, for the metrics |
| `app/cli.py` | `serve` uses `LOG_FORMAT`; **new** `feedback` command |
| `app/config.py`, `.env.example` | `LOG_FORMAT`, `LOG_LEVEL`, `LOG_CONTENT`, `TRACING`, `LANGSMITH_*`, `OTEL_*`, `SERVICE_NAME`, `GOOGLE_CLOUD_PROJECT`, `METRICS`, `FEEDBACK_*` |
| `evals/feedback.py` | **new:** 👎 → candidate golden questions |
| `observability/` | **new:** `prometheus.yml`, `alerts.yml`, Grafana provisioning and dashboard, `gcp/` alert policies and setup |
| `docker-compose.yml` | `prometheus`, `grafana`, `jaeger` |
| `ui/` | 👍/👎 under each answer; the Observability diagram |
| `tests/test_observability.py` | **new:** 16 tests, offline (in-memory span exporter, fake LangSmith) |

## ▶️ Try it

```bash
git checkout 16-observability
uv sync
# copy the new "Observability" block from .env.example into .env

uv run pytest                                     # 538 passed, 37 skipped, 1 xfailed
uv run pytest tests/test_observability.py -v      # this section's 16, offline

# The monitoring stack, then the API with traces and JSON logs
docker compose up -d prometheus grafana jaeger
TRACING=otel LOG_FORMAT=json uv run python -m app.cli serve
#   (TRACING=both also sends to LangSmith: LANGSMITH_API_KEY in .env)
uv run streamlit run ui/streamlit_app.py          # ask a few questions, click 👍/👎

curl -s localhost:8000/metrics | grep documind_answers_total
uv run python -m app.cli feedback
uv run python -m evals.feedback
```

What to look for:

- Every response has an `X-Request-ID` header and a `request_id`. Search the logs for it:
  the request line, the `answer` line and the OpenAI calls all carry it and the trace id.
- Jaeger (`localhost:16686`, service `documind-api`): open the slowest trace. Which node
  took the time? How many model calls?
- Grafana (`localhost:3000` → Dashboards → DocuMind): p95, cost per hour, time per node.
- Prometheus (`localhost:9090/alerts`): the four rules. Ask 20 questions at once and
  watch `SlowAnswers` turn pending.

## ✍️ Exercises

1. Add a span around the web search (`app/tools/web.py`) with the number of pages found.
   In the trace above, `web_search` is a node with nothing inside it.
2. **Sampling:** at 100 requests a second you don't keep every trace. Use
   `TraceIdRatioBased(0.1)` to keep 10%. Then keep **every** trace of a 👎 or an error
   (tail sampling: why can't the SDK do that alone?).
3. Add a metric for the retrieval: `documind_retrieval_top_score` (a histogram of the
   reranker's best score). A drop means the documents no longer match what users ask.
4. Write the alert you would want for the 👎 above: "answers from the web route went up".
5. Langfuse is an open-source LangSmith you can host yourself. Add `TRACING=langfuse`
   with its LangChain callback. What do you get that OpenTelemetry doesn't show?
6. Run `evals.feedback`, fix the candidate (`answerable: false`), add it to a
   `golden.v2.jsonl`, and run `evals.run` on it. Does DocuMind pass now? What would make it?

## ⏭️ Still missing

Uploads are processed inside the API server: a 50-page PDF ties up a worker for a minute,
and a restart loses the job. There is no way to update one document without
re-ingesting, or to re-index everything after a chunking change. **Next:** 17 · Scalable
ingestion with background workers (a queue, Celery/RQ + Redis workers, job status,
incremental updates and re-indexing; Cloud Run jobs and Memorystore on Google Cloud) →
`git checkout 17-ingestion-workers` *(coming)*
