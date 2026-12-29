# 04 · Advanced Retrieval

**Where it fits:** after Section 3, DocuMind stores clean chunks in a real vector database and can
filter them. But it still finds chunks with **one** technique, vector similarity, and sends the
top 4 straight to the LLM. This section makes retrieval find the *right* chunks: keyword search
next to vector search, a second careful pass that reranks the candidates, and better search
queries before any of that.

```mermaid
flowchart LR
    Q[question] --> T["transform<br/>rewrite · multi-query<br/>HyDE · decompose"]
    T --> V[vector search]
    T --> B[BM25 keyword search]
    V --> F["RRF<br/>20 candidates"]
    B --> F
    F --> R["rerank<br/>LLM or cross-encoder"]
    R --> P["best 4<br/>(+ parent sections)"]
    P --> G[generate]
    style T fill:#3a3220,stroke:#D4A537
    style F fill:#3a3220,stroke:#D4A537
    style R fill:#3a3220,stroke:#D4A537
```

Everything from Sections 1–3 is still here. See what changed:

```bash
git diff 03-vector-databases 04-advanced-retrieval --stat
git diff 03-vector-databases 04-advanced-retrieval -- app/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 4.1 | Where retrieval fails: vocabulary mismatch, exact terms, multi-part questions, "lost in the middle" | 🎓 |
| 4.2 | Two-stage retrieval: many candidates fast, then the best few carefully | 🎓 |
| 4.3 | BM25 and hybrid search with Reciprocal Rank Fusion | 🛠️ |
| 4.4 | Reranking: an LLM or a cross-encoder, behind one factory | 🛠️ |
| 4.5 | Query transformations: rewrite, multi-query, HyDE, decomposition | 🛠️ |
| 4.6 | Parent-document and contextual retrieval | 🛠️ |
| 4.7 | Measuring it: hit rate and MRR per technique | 🛠️ |

---

## 🎓 4.1 Where retrieval fails

| Failure | Example (from our sample docs) | Why vector search alone misses it | Fix in this section |
|---|---|---|---|
| **Exact terms** | *Which office is at Torstraße 88?* · *Where do visitors park at HQ? (P2)* | An embedding captures *meaning*; codes, names and addresses blur together | Hybrid search (4.3) |
| **Vocabulary mismatch** | *What's the 2FA requirement?* (the doc says **MFA**) · *per diem* (doc: **meal allowance**) | Keyword search can't match words that aren't there | Vectors (meaning) + multi-query (4.5) |
| **Follow-up questions** | *Can I carry **them** forward?* | "them" means nothing without the conversation | Rewrite (4.5) |
| **Multi-part questions** | *Laptop policy, and who do I call if it's stolen?* | One query vector lands *between* two topics | Decompose (4.5) |
| **Chunk lacks context** | *"Up to 5 unused days can be carried over"*: days of what? | The chunk itself never says "paid leave" | Contextual chunks, parents (4.6) |
| **Lost in the middle** | 20 chunks in the prompt, the answer is number 11 | LLMs read the start and end of a long context best | Rerank, send only the best 4, best first (4.4) |

## 🎓 4.2 Two-stage retrieval

```
stage 1: RECALL     fast, approximate    vectors + BM25 → 20 candidates   (FETCH_K)
stage 2: PRECISION  slow, careful        reranker       → best 4          (TOP_K)
```

Stage 1 only needs the answer to be *somewhere* in the 20. Stage 2 reads each candidate
*together with* the question, which is too slow for the whole database but fine for 20 chunks.

## 🛠️ 4.3 Hybrid search: [app/retrieval/hybrid.py](../../app/retrieval/hybrid.py)

**BM25** is the classic keyword ranking. A chunk scores higher when it contains the query's
words, and **rare words count more** (`idf`): "MFA" (in 1 chunk) beats "policy" (in 20). It's
about 40 lines in `hybrid.py`, with no extra dependency.

BM25 alone on our 12 test questions (`scripts/compare_retrieval.py`, free to run):

```
keywords (BM25)  hit rate 75%   MRR 0.65
  found:  Torstraße 88 · P2 · security@northwind.example · Report Phishing  (exact terms: all rank 1)
  missed: 2FA (doc says MFA) · WFH (doc: work from home) · per diem (doc: meal allowance)
```

Exactly the opposite strengths of vector search. So run **both** and merge them with
**Reciprocal Rank Fusion**:

```python
score(chunk) = Σ  1 / (60 + rank)      # over each ranking the chunk appears in
```

RRF uses only **ranks**, never raw scores, so a cosine similarity of 0.82 and a BM25 score of 7.4
never have to be compared. A chunk ranked 2nd by both beats one ranked 1st by only one.

The keyword index needs the chunk **texts**: `Corpus` ([corpus.py](../../app/retrieval/corpus.py))
reads them back from the vector database once and reloads only when the chunk count changes.

```bash
RETRIEVAL_MODE=hybrid     # vector | hybrid
FETCH_K=20                # candidates per search
```

Metadata filters from Section 3 still work: the vector search gets the database's own filter, BM25
gets the Python version of the same filter.

## 🛠️ 4.4 Reranking: [app/retrieval/reranker.py](../../app/retrieval/reranker.py)

Vector search compares two vectors made **separately**. A reranker reads the question and a chunk
**together**, so it can tell "mentions parking" from "answers the parking question".

Same pattern as the vector store factory: one registry, picked in `.env`:

```python
RERANKERS = {
    "none":          lambda settings, llm: None,
    "llm":           lambda settings, llm: LLMReranker(llm),
    "cross-encoder": lambda settings, llm: CrossEncoderReranker(load_cross_encoder(...)),
}
```

| `RERANKER` | How | Cost | Notes |
|---|---|---|---|
| `llm` (default) | gpt-4o-mini rates **all** candidates 0–10 in **one** call | ~1 LLM call per question | OpenAI only, no new dependency. If the reply can't be read, the search order is kept |
| `cross-encoder` | `cross-encoder/ms-marco-MiniLM-L-6-v2`, a small model trained for exactly this | Free per question; ~100 MB download, CPU time | `uv sync --extra rerank` (installs sentence-transformers + PyTorch) |
| `none` | keep the first `TOP_K` candidates in RRF order | free | the baseline |

Sources now show each chunk's **relevance** score, in the UI and in `ask --trace`.

## 🛠️ 4.5 Query transformations: [app/retrieval/query_transform.py](../../app/retrieval/query_transform.py)

A new **transform** node runs before retrieval and turns the question into one or more search
queries. With several queries, the retrieve node searches with each and merges them with RRF.

| `QUERY_TRANSFORM` | What it does | Extra LLM calls |
|---|---|---|
| `none` | search with the question as typed | 0 |
| `rewrite` (default) | follow-ups → standalone question ("Can I carry **unused paid leave** forward?") | 1, **only** when there is a conversation |
| `multi-query` | + 3 rephrasings with other words ("PTO" → "paid leave", "vacation") | 1 (+ rewrite) |
| `hyde` | + a made-up answer passage: answer-shaped text is closer to real answers than a question | 1 (+ rewrite) |
| `decompose` | splits a multi-part question into sub-questions, one search each | 1 (+ rewrite) |

The **standalone** question is also what the reranker scores against; the **original** question
(with the history) is what the LLM answers.

## 🛠️ 4.6 Parent documents and contextual chunks

**Parent-document retrieval** ([parents.py](../../app/retrieval/parents.py)): search with small,
precise chunks, but give the LLM the **whole section** each hit came from (or the whole PDF page).
Two hits from one section become one parent; overlapping text isn't repeated.

```bash
PARENT_CONTEXT=true       # or the "Send whole sections" toggle in the UI
```

**Contextual chunks** ([contextual.py](../../app/ingestion/contextual.py)) work at *ingestion*: each
chunk gets a "where am I?" line **before** it is embedded, so both searches can find it.

```
northwind_employee_handbook.md › 3. Leave Policy > 3.1 Paid Leave
Up to 5 unused days can be carried over to the next year...
```

```bash
CONTEXTUAL_CHUNKS=headers   # off | headers (title › section, free) | llm (one LLM call per chunk)
```

`llm` is Anthropic's "contextual retrieval" idea: the LLM reads the whole document and writes one
situating sentence per chunk. Better context, but one call per chunk at ingestion.

> ⚠️ Changing `CONTEXTUAL_CHUNKS` changes the chunk texts (and ids): `reset`, then `ingest` again.

## 🛠️ 4.7 Measuring it: [scripts/compare_retrieval.py](../../scripts/compare_retrieval.py)

```bash
uv run python scripts/compare_retrieval.py
```

It runs the graph's own `transform → retrieve → rerank` nodes for each technique on
[data/eval/retrieval_questions.json](../../data/eval/retrieval_questions.json), 12 questions that
are hard for *one* kind of search, and prints the hit rate and MRR (as in Section 2):

```
technique             hit rate    MRR
keywords (BM25)            75%   0.65      ← free, no API key
vector                     ..     ..       ← needs OPENROUTER_API_KEY (embeddings)
hybrid                     ..     ..
hybrid+multi-query         ..     ..       ← + 1 LLM call per question
hybrid+rerank              ..     ..       ← + 1 LLM call per question
```

Run it with your key and fill in the table: that's the point of the lecture. More technique
isn't always better. Look at what each row costs, too.

---

## 🛠️ What changed in the code

```
app/
├── config.py                    ← + RETRIEVAL_MODE, FETCH_K, RERANKER, CROSS_ENCODER_MODEL,
│                                    QUERY_TRANSFORM, PARENT_CONTEXT, CONTEXTUAL_CHUNKS
├── providers/vectorstore.py     ← + stored_documents(), count_chunks()
├── retrieval/
│   ├── hybrid.py                ← NEW: BM25, reciprocal_rank_fusion(), HybridRetriever
│   ├── corpus.py                ← NEW: cached copy of the chunk texts (for BM25 and parents)
│   ├── reranker.py              ← NEW: LLMReranker, CrossEncoderReranker, RERANKERS factory
│   ├── query_transform.py       ← NEW: rewrite, multi-query, HyDE, decompose
│   ├── parents.py               ← NEW: ParentExpander
│   └── retriever.py             ← + make_retriever(store, settings)
├── ingestion/contextual.py      ← NEW: header or LLM context before embedding
├── ingestion/pipeline.py        ← ingest() adds the context (CONTEXTUAL_CHUNKS)
├── generation/prompts.py        ← + rewrite, multi-query, HyDE, decompose, rerank, context prompts
├── graph/state.py, nodes.py     ← + search_question, queries; transform and rerank nodes
├── graph/builder.py             ← route → transform → retrieve → rerank → generate; graph_from_store()
└── cli.py                       ← ask/chat: --trace, --mode, --reranker, --transform, --parents
ui/streamlit_app.py              ← retrieval pickers in Settings; "Searched for"; relevance scores
ui/architecture.py               ← the "🏗️ Architecture" view, updated for Section 4
scripts/compare_retrieval.py     ← NEW: hit rate and MRR per technique
data/eval/retrieval_questions.json  ← NEW: 12 questions that are hard for one kind of search
tests/test_retrieval.py          ← NEW: BM25, RRF, rerankers, transforms, parents, context, graph
pyproject.toml                   ← optional extra: `rerank` (sentence-transformers)
```

---

## ▶️ Try it

```bash
uv sync                                   # nothing new is required (BM25 is built in)
# optional, for RERANKER=cross-encoder:  uv sync --extra rerank

# New settings in .env.example: copy the "Retrieval" block into your .env
uv run python -m app.cli ingest

# See every step: queries, candidates (RRF), reranked chunks (relevance)
uv run python -m app.cli ask "How much PTO do I get?" --trace
uv run python -m app.cli ask "How much PTO do I get?" --trace --mode vector --reranker none
uv run python -m app.cli ask "Which office is at Torstraße 88?" --trace --mode vector
uv run python -m app.cli ask "Laptop policy, and who do I call if mine is stolen?" --trace --transform decompose

# The experiment
uv run python scripts/compare_retrieval.py

# The UI: Settings → Retrieval, switch techniques and ask the same question again
uv run streamlit run ui/streamlit_app.py
#   → "🏗️ Architecture" at the top shows what changed from Section 3

uv run pytest -q
```

Questions to try (switch techniques between them):
- *What's the 2FA requirement?* with `--transform none`, then `multi-query`. Does a rephrasing find "MFA"?
- *Which office is at Torstraße 88?* with `--mode vector`, then `hybrid`. Where does the Berlin row rank?
- *How many leave days do I get?* then *Can I carry them forward?* Watch `rewrite` in `--trace`.
- *What happens to unused leave days?* with and without `--parents`. How much more text reaches the LLM?

## ✍️ Exercises

1. Run `compare_retrieval.py` and fill in the table. Which technique helps most per dollar spent?
2. Change RRF's `k` from 60 to 1 and to 1000. What happens to the ranking? Why is 60 a sensible middle?
3. Add a `weights` option to `reciprocal_rank_fusion()` (e.g. trust BM25 twice as much). Does the hit rate change?
4. Install the extra (`uv sync --extra rerank`), set `RERANKER=cross-encoder` and compare with `llm`: quality, speed, cost.
5. Try `CONTEXTUAL_CHUNKS=headers`, then `reset` and `ingest`. Which questions in the experiment improve?
6. Make `multi-query` generate 5 rephrasings instead of 3. Better recall, or just more noise and cost?

## ⏭️ Still missing

Retrieval now finds the right chunks, but the **answer** side is still basic: prompts aren't
versioned, citations are free text, there's no structured output, and answers arrive all at once.
**Next:** 05 · Generation and prompt engineering → `git checkout 05-generation`
