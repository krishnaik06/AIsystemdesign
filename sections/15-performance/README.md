# 15 · Performance and cost optimization

**What's missing:** DocuMind gives good answers, guarded and tested. But how long does a
question take, and where does that time go? What does one answer cost, and what does
Alice's team spend in a month? Nobody knows. The Section 14 guards also listed one
unfixed risk: **OWASP LLM10, unbounded consumption**. Any script asking questions in a
loop could run up the bill.

This section **measures first**, then spends time and money where they change the answer:

```mermaid
flowchart LR
    Q["question"] --> GI["guard_input"]
    GI --> CL{"cache_lookup"}
    CL -- hit --> E["answer<br/>in ms, $0"]
    CL -- miss --> R["route → search<br/>(queries in parallel)"]
    R --> RR["rerank → grade"]
    RR --> G["generate<br/>budget · easy → mini<br/>hard → STRONG_MODEL"]
    G --> GO["guard_output"]
    GO --> CS["cache_store"]
    CS --> L["ledger<br/>tokens · $ · per user"]
    style CL fill:#3a3220,stroke:#D4A537
    style CS fill:#3a3220,stroke:#D4A537
    style G fill:#3a3220,stroke:#D4A537
    style L fill:#3a3220,stroke:#D4A537
```

```bash
git diff 14b-nemo-guardrails 15-performance --stat
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 15.1 | Where the latency goes: measure every step | 🎓 Theory |
| 15.2 | A UsageTracker: time, tokens and dollars from LangChain callbacks | 🛠️ Code |
| 15.3 | The exact-match cache: the cheapest call is the one you don't make | 🛠️ Code |
| 15.4 | The semantic cache, and why it can give a wrong answer | 🛠️ Code |
| 15.5 | Parallel searches and batched model calls; async vs threads | 🛠️ Code |
| 15.6 | Model routing: a cheap model for easy questions, a strong one for hard ones | 🛠️ Code |
| 15.7 | Token budgets, and OpenAI's prompt cache | 🎓 Theory |
| 15.8 | Cost per request and per user: the ledger and a daily budget | 🛠️ Code |

---

## 🎓 15.1 Where the latency goes: measure every step

Never optimize what you haven't measured. `evals/perf.py` runs the 36 golden questions
(Section 12) through the real pipeline and times **every node of the graph**. Real output
(gpt-4o-mini, the default settings, $0.02 for the whole run):

```
step            runs      p50      p95  share of the time
rerank            24   1881 ms   4988 ms    30% ████████████
generate          34   1216 ms   1788 ms    19% ████████
route             36    643 ms    847 ms    14% ██████
web_search         7   3143 ms   4379 ms    13% █████
grade             24    865 ms   1071 ms    10% ████
retrieve          24    377 ms    809 ms     6% ██
database           7    809 ms   1855 ms     4% ██
chat               2   1565 ms   2045 ms     2% █
retry              4    731 ms    822 ms     2% █
guard_input       36      0 ms      0 ms     0%

36 questions · 0 errors · latency p50 4.95 s · p95 10.34 s
cost $0.00047 per question = $0.47 per 1,000 · 2743 tokens · 3.4 model calls
```

What it says:

- **The LLM reranker is the slowest step** (30%): it reads 20 candidates and scores them.
  Section 4 measured that it improves retrieval. Now you know its price: ~1.9 s per
  question. A cross-encoder (`RERANKER=cross-encoder`) is local and faster.
- **Every model call is ~0.6–1.9 s.** Route, rerank, grade, generate: four calls in a row
  is most of the 5 s. Fewer calls, or calls at the same time, is the biggest lever.
- **Retrieval itself is cheap** (377 ms, most of it embedding the question).
- **The guards are free** (0 ms): rules, regexes. The LLM classifier would add a call.
- **Money:** $0.47 per 1,000 questions. Cheap, until 10,000 employees ask 20 a day.

The syllabus says "embedding, retrieval, reranking, generation". The measurement adds
what a textbook leaves out: **routing and grading cost as much as generating**.

## 🛠️ 15.2 A UsageTracker: time, tokens and dollars from LangChain callbacks

`app/usage/tracker.py`. A LangChain **callback handler** is told about every runnable
that starts and ends. LangGraph tags each one with its node (`metadata["langgraph_node"]`),
so one handler can charge every model call to the step that made it:

```python
def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, **kwargs):
    node = (metadata or {}).get("langgraph_node")
    if node and kwargs.get("name") == node:      # the node's own run, not one inside it
        self._nodes[run_id] = (node, time.perf_counter())

def on_llm_end(self, response, *, run_id, **kwargs):
    usage = message.usage_metadata                # input_tokens, output_tokens, cache_read
    model = message.response_metadata["model_name"]   # "gpt-4o-mini-2024-07-18"
```

Pass it per request, so requests never mix their numbers:

```python
tracker = UsageTracker()
graph.invoke(state, config={"callbacks": [tracker]})
usage = tracker.summary(prices)    # latency per step · tokens · $ per model
```

The prices live in `app/usage/prices.py`, per million tokens, with the date they were
checked. A dated model name matches its family (`gpt-4o-mini-2024-07-18` → `gpt-4o-mini`,
the longest prefix, never `gpt-4o`). Prices change: override them in `.env` with
`MODEL_PRICES={"gpt-4o-mini": [0.15, 0.075, 0.60]}`. A model with no price is reported as
**unpriced**, never guessed.

Every answer now carries what it cost: `usage` in `ChatResponse`, a line in the CLI, a
caption in the UI.

```
⏱ 5.98 s · 4 model calls · 3,260 tokens · $0.00057 · gpt-4o-mini
   rerank            1850 ms  ██████
   grade             1497 ms  █████
   generate          1302 ms  ████
   route              778 ms  ███
   retrieve           540 ms  ██
```

What it can't see: the embedding calls (LangChain gives embeddings no callbacks; ~$0.000001
per question) and calls made by libraries with their own HTTP clients (NeMo's, 14b).

## 🛠️ 15.3 The exact-match cache: the cheapest call is the one you don't make

Employees ask the same things all the time. `app/cache/answers.py` keeps answers in
SQLite (`CACHE_DB`), and two graph nodes use it, like the guards in Section 14:

```
START → guard_input → cache_lookup ─┬─ hit ─────────────────────────────────► END
                                    └─ miss ─► route → … → guard_output → cache_store → END
```

The lookup comes **after** the input guard (a blocked question is never answered from the
cache) and the store **after** the output guard (only a cleaned answer is kept). Both are
in the graph, so the API, the UI, the CLI and the evals all get them.

`CACHE=exact` (the default) matches the **normalized** question: case, spaces and
punctuation don't count ("How many leave days?!" = "how many leave days").

**What may be cached** is the hard part. A wrong cached answer is served with confidence,
to everyone, until it expires:

| Never cached | Why |
|---|---|
| follow-ups (any history) | "and for contractors?" means something else in every conversation |
| "I don't know" | the documents may have the answer tomorrow |
| the database and the web | live data |
| answers with a guard warning, blocked questions | only clean answers are given twice |
| another scope | the key includes the filters, the tenant and the groups (Section 11) and the allowed routes |
| other settings | the key includes a hash of every setting that changes an answer (`cache_namespace()`) |

The whole cache is cleared when documents are ingested or deleted (API, CLI): a new
handbook can change any answer. And answers expire after `CACHE_TTL_HOURS` (24).

Measured: `evals.perf --cache` asks the 36 questions twice:

```
               p50     p95  cost/question
first        4.78s  11.85s $      0.00043
again        0.00s   9.09s $      0.00012

20 of 36 answered from the cache. Not cached: 'I don't know', the database and the web,
and answers with warnings.
```

A hit takes under 10 ms and costs nothing. The 16 misses are exactly the rules above: the
web, the database, "I don't know", small talk. On the CLI:

```
⏱ 0.01 s · 0 model calls · 0 tokens · $0.00000 · cache hit (exact)
```

## 🛠️ 15.4 The semantic cache, and why it can give a wrong answer

`CACHE=semantic`: after the exact lookup, embed the question and look for a stored one
with a cosine similarity of at least `SEMANTIC_CACHE_THRESHOLD`. "What's my annual leave
allowance?" could then reuse "How many days of paid leave do I get per year?".

The danger is that two questions can be close in meaning and still need different
answers. `evals/cache_eval.py` measures it on `evals/datasets/cache_pairs.v1.jsonl`:
15 paraphrase pairs (one answer fits both) and 15 near misses (different answers). Real
output, `text-embedding-3-small`:

```
  0.943 DIFF  What was revenue in Q3 2024?        ~ What was revenue in Q3 2025?  (key terms differ)
  0.921 same  What does the Brightline vendor FAQ ~ What is Brightline's returns policy, per the FAQ?
  0.903 DIFF  What was revenue in Q3?             ~ What was revenue in Q4?       (key terms differ)
  0.885 same  How many days of paid leave do I... ~ how many paid leave days do I get each year
  0.853 DIFF  Can contractors get a company laptop? ~ Can employees get a company laptop?
  0.817 DIFF  How many days of paid leave ...     ~ How many days of sick leave ...
  ...
  0.596 same  How many days of paid leave ...     ~ What is my annual leave allowance?
  0.587 same  What is the dress code?             ~ What am I supposed to wear to the office?

threshold   calls saved   wrong answers   wrong, no key-term rule
     0.80      4/15            3/15                 5/15
     0.85      3/15            1/15                 3/15
     0.88      2/15            0/15                 2/15
     0.90      1/15            0/15                 2/15
     0.92      1/15            0/15                 1/15
     0.96      0/15            0/15                 0/15
```

Read it carefully:

- **The near misses score higher than most paraphrases.** "Q3 2024" vs "Q3 2025" is 0.943;
  "dress code" vs "what to wear" is 0.587. Embeddings measure shared words and topic, not
  "same answer".
- **The key-term rule** (`key_terms()`): a semantic hit also needs the same numbers and
  names (capitalized words inside the sentence). It removes the worst wrong answers
  (Q3/Q4, 2024/2025, Berlin/Paris) for free.
- **At a safe threshold the semantic cache saves little:** 1 or 2 of 15 paraphrases. The
  large embedding model does no better (0 wrong at 0.85, but only 2 of 15 saved).

So the default is `CACHE=exact`, and `semantic` is a choice you tune on **your own users'
questions** with `evals.cache_eval`. Real systems that rely on semantic caching (FAQ bots,
support) also restrict it to vetted question-answer pairs.

## 🛠️ 15.5 Parallel searches and batched model calls; async vs threads

Three places did independent work one item after another:

| Where | Before | Now |
|---|---|---|
| multi-query / decompose search (`retrieve` node) | 4 queries in a row | a `ThreadPoolExecutor`: all at once |
| `CONTEXTUAL_CHUNKS=llm` at ingestion | `chain.invoke` per chunk | `chain.batch(..., max_concurrency=MAX_CONCURRENCY)` |
| embeddings at ingestion | already batched | `OpenAIEmbeddings` sends up to 1,000 texts per request |

Measured with `evals.perf --ingest data/sample` (38 chunks, one context call each):

```
  MAX_CONCURRENCY=1  38 chunks ·  35.8 s · 38 calls · 20,485 input tokens · $0.0036
  MAX_CONCURRENCY=8  38 chunks ·   5.6 s · 38 calls · 20,485 input tokens · $0.0035
```

**6.4× faster, same cost.** The calls were waiting on the network, not working.
`MAX_CONCURRENCY` stays below your OpenAI rate limit: batching faster than the limit
only buys `429` errors and retries.

**Async vs threads.** The syllabus says "async everywhere". DocuMind's graph nodes are
plain functions, and the FastAPI routes are `def` (Section 6): FastAPI runs each request
in a worker thread, so 40 requests can wait on OpenAI at the same time. Measured with
`evals.perf --concurrent 8`:

```
   1 at once: 36 questions in 181.2 s =  11.9 per minute · each: p50 5.01 s, p95 11.72 s
   8 at once: 36 questions in  28.0 s =  77.1 per minute · each: p50 5.26 s, p95 10.52 s
```

**6.5× the throughput, and each question is barely slower.** Threads are fine while the
server waits on a few dozen calls at once. `async` (LangGraph's
`ainvoke`, `ChatOpenAI.ainvoke`, `async def` routes) pays off with **hundreds** of
concurrent streams: one thread per waiting request then costs memory, and the thread
pool becomes the limit. The change is mechanical but touches every node, so measure your
concurrency first. Section 17 moves ingestion to background workers, which is the other
answer to "slow work in a request".

## 🛠️ 15.6 Model routing: a cheap model for easy questions, a strong one for hard ones

Most questions are easy ("how many days of leave?": one passage, one number), and
gpt-4o-mini answers them nearly as well as gpt-4o at 1/16 of the price. `MODEL_ROUTING=rules`
(`app/generation/routing.py`) sends the hard ones to `STRONG_MODEL`, **for the answer
only** (the router, the reranker and the grader stay cheap):

```python
def why_hard(question, documents) -> str | None:
    if match := HARD_WORDS.search(question):      # compare, why, explain, calculate, both...
        return f'"{match.group(0).lower()}"'
    if question.count("?") > 1:                  return "several questions"
    if len(question.split()) > 30:               return "long question"
    if len(our_document_sources) >= 3:           return "3 documents to combine"
    if any(d.metadata["content_type"] == "table" for d in documents):
        return "a table to read"
    return None                                   # → the cheap model
```

Free rules, microseconds, and the reason is shown: `generate → model → gpt-4o ("compare")`.
Our first version counted web pages as "documents to combine", so every web fallback
("What is the dress code?": not in the documents) went to gpt-4o. The trace showed it,
and web pages no longer count. Read the reasons in your traces.

Does it pay? `evals.perf --compare-routing --judge` answers the golden questions three
ways:

```
                        correct  judge  strong     p50     cost/q  per 1,000
all gpt-4o-mini            0.77   0.77    0/36   5.01s $  0.00050 $     0.50
routed                     0.77   0.78    0/36   4.77s $  0.00040 $     0.40
all gpt-4o                 0.83   0.87   32/36   3.99s $  0.00935 $     9.35
```

An honest result: **the rules sent none of the 36 golden questions to gpt-4o.** The
golden set has no "compare" or "why" questions, so routed = all cheap (the cost
difference is noise: different questions fell back to the web). The comparison question
in the CLI demo was routed, at 8× the cost of an easy one.

And gpt-4o everywhere is better (0.83 vs 0.77 correct) at **19× the cost**, but look
where it wins: `berlin-manager`, `revenue-europe-q3`, `segment-chart` (the database
route) and `phishing` (sent to small talk by the cheap router). The gains are in the
**router and text-to-SQL**, steps routing doesn't touch. The lesson of 15.1 again:
measure per step, then route the step that needs it (exercise 3: a strong model for
`write_sql` only).

A classifier (the cheap model asked "easy or hard?", or a small trained model) may pick
better than rules, for one more call. Measure it the same way: exercise 3.

## 🎓 15.7 Token budgets, and OpenAI's prompt cache

Input tokens are most of the bill: every call sends a prompt, passages and history of
hundreds of tokens and gets back a route name, a few scores or a short answer. Two caps:

- `CONTEXT_TOKEN_BUDGET`: the passages sent to the answer, best-ranked first, until the
  budget is used. The first passage always stays. The answer's `[n]` and the sources
  shown are the passages kept: `generate → budget → 2 passages fit in 600 tokens`.
- `MAX_ANSWER_TOKENS`: the longest answer the model may write (`max_tokens`). Output
  tokens cost 4× input ones. Too low cuts the JSON answer off: leave room.

Both default to `0` (no limit): measure what they cost in quality with
`evals.run --set context_token_budget=600` before you turn them on.

**OpenAI's prompt cache** is automatic: a prompt whose first 1,024+ tokens were seen in
the last few minutes is billed at half price for those tokens (`cached_tokens` in
`usage`). It rewards one habit: **put what never changes first** (the system prompt, the
rules), and what changes (passages, the question) last. DocuMind's prompts already do.
On data/sample it saved nothing: our prompts are under 1,024 tokens. Long system prompts
and long documents are where it pays.

## 🛠️ 15.8 Cost per request and per user: the ledger and a daily budget

`app/usage/ledger.py`: every answer is one row in SQLite (`USAGE_DB`): who, when, the
route, cache hit or not, latency, tokens, cost. Then:

```
GET /usage                     your own totals today and for 30 days; an admin also sees
                               every user of their tenant, biggest spender first
uv run python -m app.cli usage
```

```
Usage since 2026-11-16 (UTC) · ledger storage/usage.db

  user                     requests  cached     tokens       cost  avg time
  local                           5       1     16,678 $   0.0168     7.28s
```

`USER_DAILY_BUDGET_USD=0.50`: a user who has spent that much today (UTC) gets
**429 `budget_exceeded`** until midnight, checked **before** any model call. This closes
Section 14's open item, OWASP LLM10: a leaked key or a runaway script can now spend one
user's daily budget, not the company's.

SQLite is fine for one server. Several API servers write to Postgres, or send the same
numbers to the metrics stack: Section 16 puts p95 latency, tokens and cost on dashboards.

---

## What changed

| File | Change |
|---|---|
| `app/usage/` | **new:** `tracker.py` (UsageTracker callback), `prices.py`, `ledger.py` |
| `app/cache/answers.py` | **new:** the answer cache: exact, semantic with key terms, TTL, scope |
| `app/graph/cache.py` | **new:** `cache_lookup` and `cache_store` nodes, `add_cache()` |
| `app/graph/builder.py`, `agent.py`, `guards.py` | the cache around both graphs; `cache_namespace()`; routing and budget passed to `generate` |
| `app/graph/nodes.py` | parallel multi-query search; `generate`: budget and model routing |
| `app/generation/routing.py` | **new:** `why_hard()`, `within_budget()` |
| `app/ingestion/contextual.py` | context calls in one `chain.batch` |
| `app/api/services.py`, `schemas.py` | `usage`, `cached`, `model` in every answer; ledger; 429 budget; cache cleared on ingest |
| `app/api/routes/usage.py` | **new:** `GET /usage` |
| `app/cli.py` | the cost line, step times in `--trace`, `--cache`, `--routing`, `--budget`, `usage` |
| `app/config.py`, `.env.example` | `CACHE*`, `MODEL_ROUTING`, `STRONG_MODEL`, budgets, `MAX_CONCURRENCY`, `MODEL_PRICES`, `USAGE_DB`, `USER_DAILY_BUDGET_USD` |
| `evals/perf.py`, `evals/cache_eval.py` | **new:** profile, cache effect, routing, concurrency, ingestion; threshold tuning |
| `evals/run.py`, `metrics.py` | cost and tokens per question in every report (cache off) |
| `ui/` | cost and cache caption under each answer; the Performance diagram |
| `tests/test_performance.py` | **new:** 37 tests, offline |

## ▶️ Try it

```bash
git checkout 15-performance
uv sync
# copy the new "Performance and cost" block from .env.example into .env

uv run pytest                                     # 521 passed, 37 skipped, 1 xfailed
uv run pytest tests/test_performance.py -v        # this section's 37, offline

# The cost of every answer, and the cache
uv run python -m app.cli ask "How many days of paid leave do I get per year?" --trace
uv run python -m app.cli ask "how many days of paid leave do I get per year"   # a hit
uv run python -m app.cli ask "Compare the paid leave and the sick leave rules" --routing --trace
uv run python -m app.cli usage

# Measure (needs OPENROUTER_API_KEY, cents per run)
uv run python -m evals.perf                       # where the time goes
uv run python -m evals.perf --cache               # misses, then hits
uv run python -m evals.perf --compare-routing --judge
uv run python -m evals.perf --ingest data/sample  # one by one vs batched
uv run python -m evals.cache_eval                 # the semantic threshold
```

What to look for:

- The first question prints `⏱ … 4 model calls … $0.0005` and each step's time; the
  second, `0 model calls · $0.00000 · cache hit (exact)`, in about 10 ms.
- The comparison question: `generate → model → gpt-4o ("compare")`, about 8× the cost of
  the leave question.
- In the UI, each answer's caption shows its tokens, cost and model, and `⚡ cached`.
- `curl localhost:8000/usage` after a few questions; set `USER_DAILY_BUDGET_USD=0.001`
  and watch the next question get a 429.

## ✍️ Exercises

1. Try `RERANKER=cross-encoder` (`uv sync --extra rerank`): `evals.perf` for the time,
   `evals.run` for the quality. Is the reranker's 30% of the latency worth it?
2. Run the grader and the reranker at the same time: the grader doesn't need the
   reranker's scores, only its top passages. What does it save, and what breaks?
3. Route by step, not by question: `STRONG_MODEL` for text-to-SQL only (the database
   route lost the most with gpt-4o-mini). Measure it with `--compare-routing`. Then try a
   classifier (the cheap model answers "easy" or "hard") instead of the rules.
4. Add 20 of your own question pairs to `cache_pairs.v1.jsonl`. Where is your threshold?
5. Find the `CONTEXT_TOKEN_BUDGET` where `evals.run`'s correctness starts to drop.
6. Make the semantic cache scale: store the question vectors in the vector database
   (a `cache` collection per scope) instead of scanning SQLite rows.

## ⏭️ Still missing

The numbers exist, but only in reports you run by hand and in one request's response.
Nobody is alerted when p95 latency doubles at 3 a.m., and a slow answer can't be traced
back to the prompt it sent. **Next:** 16 · Observability (structured logs and request
ids, tracing with LangSmith or OpenTelemetry, metrics dashboards, Cloud Logging and Cloud
Trace on Google Cloud, a 👍/👎 feedback loop) → `git checkout 16-observability`
