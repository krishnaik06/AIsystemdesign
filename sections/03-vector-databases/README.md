# 03 · Vector Databases

**Where it fits:** after Section 2, DocuMind stores clean, well-labelled chunks, but only in a
local Chroma folder, and it always searches **everything**. This section looks inside the vector
database: how it finds neighbours fast, how to choose one, how to switch with one config line,
and how to search only part of the knowledge base with **metadata filters**.

```mermaid
flowchart LR
    APP[ingest · retrieve · UI · CLI] --> F["get_vector_store()<br/>VECTOR_STORE=..."]
    F --> C[(Chroma<br/>local folder)]
    F --> QL[(Qdrant<br/>local folder)]
    F --> QS[(Qdrant server<br/>Docker / cloud)]
    style F fill:#3a3220,stroke:#D4A537
```

Everything from `01-basic-rag` and `02-ingestion` is still here. See what changed:

```bash
git diff 02-ingestion 03-vector-databases --stat
git diff 02-ingestion 03-vector-databases -- app/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 3.1 | What a vector database does (and what a list of vectors doesn't) | 🎓 |
| 3.2 | ANN search: IVF and HNSW, and the recall vs speed trade-off | 🎓 |
| 3.3 | Choosing a vector DB: Chroma, Qdrant, pgvector, Pinecone, Weaviate | 🎓 |
| 3.4 | One factory, two databases: adding Qdrant | 🛠️ |
| 3.5 | Metadata filtering: one neutral filter, translated per database | 🛠️ |
| 3.6 | Collections vs filters: separating data (namespaces, tenants) | 🎓 |
| 3.7 | Running Qdrant as a server with Docker | 🛠️ |

---

## 🎓 3.1 What a vector database does

A Python list of vectors plus `numpy` can already find the nearest chunk. A vector database adds
what a real application needs:

| Need | Why a plain list isn't enough |
|---|---|
| **Fast search at scale** | Comparing a question with 10 million vectors on every message is too slow → ANN indexes (3.2) |
| **Metadata stored with vectors** | "Only HR documents", "only this tenant" → filters (3.5) |
| **Insert, update, delete by id** | Re-ingesting a file must overwrite its chunks, not duplicate them |
| **Persistence and backups** | Embeddings cost money; don't recompute them on every restart |
| **Many apps, many users** | A server that several processes can use at once (3.7) |

## 🎓 3.2 ANN search: trading recall for speed

**Exact (brute-force) search** compares the question with *every* vector. It is always right, but
the cost grows linearly: 10× the documents, 10× slower. **Approximate nearest neighbour (ANN)**
indexes look at only a small part of the data and accept missing a few true neighbours.

| Index | Intuition | The knob | Used by |
|---|---|---|---|
| **IVF** (inverted file) | Cluster the vectors (k-means). Search only the clusters closest to the question | `nprobe`: how many clusters to search | FAISS, pgvector (`ivfflat`), Milvus |
| **HNSW** (hierarchical navigable small world) | A layered graph: long jumps on the top layers, short hops at the bottom, like motorways then local roads | `ef`: how many candidates to keep while walking; `M`: links per node | Chroma, Qdrant, Weaviate, pgvector (`hnsw`) |

**Recall@k** = the share of the true top-k neighbours the index actually found.
Turning the knob up means more recall, more time, and (for HNSW's `M`) more memory.

**See it yourself:** [scripts/ann_demo.py](../../scripts/ann_demo.py) builds a tiny IVF index with numpy:

```
$ uv run python scripts/ann_demo.py
100,000 vectors × 128 dims · 200 queries · top-10

search             scanned  ms/query  recall@10
exact              100,000      2.90       100%
IVF nprobe=1           536      0.14        61%
IVF nprobe=2           914      0.28        87%
IVF nprobe=4         1,559      0.54        98%
IVF nprobe=8         3,145      1.09       100%
```

Scanning **1.6%** of the vectors finds **98%** of the true neighbours, about 5× faster.
(Your timings will differ. This demo is plain Python, so at large `nprobe` it gets *slower*
than exact search; real databases implement the same idea in C++/Rust.)

## 🎓 3.3 Choosing a vector database

| | Runs as | Strengths | Watch out for | Pick it when |
|---|---|---|---|---|
| **Chroma** | Embedded in your app, or a server | Easiest start, zero setup | Fewer production features | Learning, prototypes, small apps |
| **Qdrant** | Server (Docker / cloud); Python client also has a local mode | Rich payload filtering, fast (Rust), open source | One more service to run | Production RAG with filters, self-hosting |
| **pgvector** | An extension inside PostgreSQL | Vectors next to your SQL data: joins, transactions, one database to run | Tuning at very large scale | You already run Postgres |
| **Pinecone** | Fully managed SaaS | No servers to operate, scales for you | Vendor lock-in, cost, data leaves your infrastructure | You want zero ops |
| **Weaviate** | Server (Docker / cloud) | Built-in hybrid search (keyword + vector), modules | More concepts to learn | Hybrid search out of the box |

> **FAISS** is a *library* (indexes in memory), not a database: no server, no metadata store.
> Great inside other systems and for research.

**Questions to ask:** how many vectors (thousands or billions)? Do you need filters? Who operates
it (you, or a cloud vendor)? Can the data leave your network? Do you already run Postgres?

## 🛠️ 3.4 One factory, two databases: [app/providers/vectorstore.py](../../app/providers/vectorstore.py)

```python
BUILDERS = {"chroma": make_chroma, "qdrant": make_qdrant}

def get_vector_store(settings, embeddings) -> VectorStore:
    return BUILDERS[settings.vector_store](settings, embeddings)
```

Switch in `.env`, no code change:

```bash
VECTOR_STORE=qdrant      # chroma | qdrant
QDRANT_URL=              # empty = a local folder (storage/qdrant), no server needed
```

Everything else talks to LangChain's `VectorStore` interface (`add_documents`, `as_retriever`),
so ingestion, retrieval and the graph didn't change. Three small things did:

| What | Why |
|---|---|
| `make_qdrant()` creates the collection if missing | Qdrant needs the vector **size** and **distance** up front (we embed one probe text to learn the size) |
| `stored_metadatas()` and `clear_vector_store()` | Listing and emptying a store are **not** part of the common interface: one `isinstance` branch per database, in one file |
| `chunk_id()` now returns a **UUID** | Qdrant accepts only UUIDs or integers as ids. Same hash, new format, so it works everywhere |

> ⚠️ **Coming from Section 2?** The id format changed, so run `uv run python -m app.cli reset`
> before `ingest`, or old and new chunks will sit side by side.

**Qdrant's local mode** keeps data in a folder like Chroma, but **locks** it: only one process can
open it at a time. Running the Streamlit UI and the CLI together? Use the server (3.7).

## 🛠️ 3.5 Metadata filtering: [app/retrieval/filters.py](../../app/retrieval/filters.py)

Section 2 stored `source`, `file_type`, `section`, `page` and `row` with every chunk. Now we use them.
The app writes a filter in **one neutral form**:

```python
{"source": "northwind_offices.csv"}                   # equals
{"file_type": ["pdf", "docx"]}                         # any of
{"file_type": "docx", "section": "2. Hotel Limits"}    # AND
```

…and `to_native_filter()` translates it, because every database speaks its own filter language:

```python
Chroma     {"$and": [{"file_type": {"$in": ["pdf", "docx"]}}, {"section": "2. Hotel Limits"}]}
Qdrant     Filter(must=[FieldCondition(key="metadata.file_type", match=MatchAny(any=[...])), ...])
In-memory  lambda doc: ...      # tests
```

The filter travels through the graph state (`state["filters"]`), and the retrieve node passes it
to the search for **that one question**: `retriever.invoke(question, filter=...)`.

**Where you use it:**
- **UI:** the sidebar's **Search only in** box: pick files, or leave it empty for all documents.
- **CLI:** `ask "..." --source northwind_offices.csv` or `chat --file-type docx html`.

**Filter during the search, not after.** Qdrant and Chroma apply the filter *inside* the vector
search ("pre-filtering"), so you still get `k` results. Filtering the top-k *afterwards*
("post-filtering") can leave you with 0 of 4 chunks when the matching ones ranked 5th to 10th.

## 🎓 3.6 Collections vs filters: separating data

| Approach | How | Good for | Trade-off |
|---|---|---|---|
| **Separate collections** (Pinecone: namespaces) | `COLLECTION_NAME=hr_docs`, `COLLECTION_NAME=eng_docs` | Hard separation: environments (dev/prod), different embedding models, few large tenants | Many collections = more overhead; can't search across them in one query |
| **One collection + a filter** | Store `department` / `tenant_id`, filter on every search | Many small tenants, cross-searching | Forget the filter once and data leaks: enforce it in ONE place |

DocuMind uses one collection (`COLLECTION_NAME`), with filters for narrowing. Section 11
(multi-tenancy) builds on this to keep companies' data apart.

## 🛠️ 3.7 Qdrant as a server

```bash
docker compose up -d qdrant                      # see docker-compose.yml
# .env:  VECTOR_STORE=qdrant   QDRANT_URL=http://localhost:6333
uv run python -m app.cli ingest
# dashboard: http://localhost:6333/dashboard
```

Same code, same collection name: only the client's address changed. For Qdrant Cloud, set
`QDRANT_URL` to your cluster URL and `QDRANT_API_KEY` to its key.

---

## 🛠️ What changed in the code

```
app/
├── config.py                 ← + VECTOR_STORE, QDRANT_URL, QDRANT_API_KEY, QDRANT_PATH
├── providers/vectorstore.py  ← builders for Chroma and Qdrant; stored_metadatas(), clear_vector_store()
├── retrieval/
│   ├── filters.py            ← NEW: neutral filter → Chroma / Qdrant / in-memory filter
│   └── retriever.py          ← + retrieve(retriever, question, filters)
├── graph/state.py, nodes.py  ← + optional `filters` in the state, used by the retrieve node
├── ingestion/pipeline.py     ← chunk ids are UUIDs
└── cli.py                    ← + stats; ask/chat take --source and --file-type
ui/streamlit_app.py           ← "Search only in" filter; shows which vector DB is used
ui/architecture.py            ← the "🏗️ Architecture" view, updated for Section 3
scripts/ann_demo.py           ← NEW: IVF vs exact search, recall vs speed (offline)
docker-compose.yml            ← NEW: Qdrant server
tests/test_vector_stores.py   ← NEW: the same tests on Chroma AND Qdrant, filters, ANN demo
```

---

## ▶️ Try it

```bash
uv sync                                               # installs langchain-qdrant

# ANN theory, offline
uv run python scripts/ann_demo.py

# Switch to Qdrant (local folder): set VECTOR_STORE=qdrant in .env, then
uv run python -m app.cli ingest
uv run python -m app.cli stats
uv run python -m app.cli ask "Is there parking?" --source northwind_offices.csv
uv run python -m app.cli ask "What does a hotel cost?" --file-type docx

# The UI: pick files in "Search only in", then ask
uv run streamlit run ui/streamlit_app.py
#   → "🏗️ Architecture" at the top shows what changed from Section 2

uv run pytest -q          # every vector store test runs on Chroma AND Qdrant
```

Questions to try with filters:
- *Is there parking?* with **Search only in** = `northwind_offices.csv`, then with no filter. Which sources change?
- *What is reimbursed?* filtered to the `.docx` file, then to the handbook. Two different answers from two documents.
- Filter to the IT policy and ask *How many leave days do I get?* It should say it doesn't know: the answer isn't in the files you allowed.

## ✍️ Exercises

1. Run `ann_demo.py` with `--lists 64` and `--lists 1024`. How do recall and speed change at `nprobe=1`? Why?
2. Ingest the sample docs into **both** Chroma and Qdrant (switch `VECTOR_STORE`, ingest twice). Do the same questions retrieve the same chunks? Why might they differ slightly?
3. Add a `page` range filter (`{"page": {"gte": 2}}`) for Chroma (`$gte`) and Qdrant (`models.Range`). Which file changes?
4. Add a **pgvector** builder (`langchain-postgres`) to `BUILDERS`, with Postgres in `docker-compose.yml`. Which helpers need a new `isinstance` branch?
5. Add a "File type" multiselect next to "Search only in" in the UI. How do you combine both into one filter?
6. Use `COLLECTION_NAME` to keep two knowledge bases (e.g. `northwind` and `personal`) and switch between them. When would you prefer that over a filter?

## ⏭️ Still missing

The database is solid, but retrieval is still **pure vector similarity**: it misses exact terms
(product codes, names), struggles with multi-part questions, and returns chunks in a so-so order.
**Next:** 04 · Advanced retrieval → `git checkout 04-advanced-retrieval`
