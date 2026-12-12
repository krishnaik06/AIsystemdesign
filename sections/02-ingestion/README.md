# 02 · The Ingestion Pipeline in Depth

**Where it fits:** v0.1 works, but only on `.md`, `.txt` and `.pdf`, with one chunking method and
almost no metadata. Real companies keep knowledge in Word files, intranet pages and spreadsheets.
This section upgrades the **Load → Chunk** half of the pipeline, and adds the metadata that
later sections use for filtering and citations.

```mermaid
flowchart LR
    F[PDF · DOCX · HTML · CSV · MD] --> L[loaders.py<br/>clean text + structure]
    L --> C[chunker.py<br/>fixed / recursive / markdown]
    C --> M[metadata<br/>source · section · page · row · date]
    M --> V[(Chroma)]
    style L fill:#3a3220,stroke:#D4A537
    style C fill:#3a3220,stroke:#D4A537
    style M fill:#3a3220,stroke:#D4A537
```

Everything from `01-basic-rag` is still here (the graph, the CLI, the Streamlit UI, the tests).
Only the gold boxes change. See exactly what changed with:

```bash
git diff 01-basic-rag 02-ingestion --stat
git diff 01-basic-rag 02-ingestion -- app/ingestion/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 2.1 | Garbage in, garbage out: why parsing decides answer quality | 🎓 |
| 2.2 | File formats: what goes wrong with PDF, DOCX, HTML and tables | 🎓 |
| 2.3 | A loader registry: DOCX, HTML and CSV loaders | 🛠️ |
| 2.4 | Chunking strategies: fixed, recursive, semantic, structure-aware | 🎓 |
| 2.5 | A configurable chunker | 🛠️ |
| 2.6 | Metadata design: what to store with every chunk | 🎓 |
| 2.7 | Section-aware citations in the prompt, CLI and UI | 🛠️ |
| 2.8 | Experiment: compare 3 chunking strategies on the same questions | 🛠️ |

---

## 🎓 2.1 Garbage in, garbage out

The LLM only sees the chunks the retriever finds. If parsing breaks a table or mixes the menu of a
web page into the text, the right answer is **never retrieved**, and no prompt can fix that.

| What went wrong while parsing | What the user sees |
|---|---|
| A table flattened into loose words: `London 280 Berlin 190` | Wrong number, or "I don't know" |
| The menu, cookie banner and footer kept from an HTML page | Chunks full of noise, worse matches |
| A heading separated from its paragraph | The chunk says "24 days" but not *of what* |
| A scanned PDF with no text layer | Empty chunks (needs OCR, out of scope here) |

**Rule:** look at your chunks before you tune anything else. That is what `app.cli inspect` is for.

## 🎓 2.2 File formats

| Format | The trap | Our loader's answer |
|---|---|---|
| **PDF** | Text order can be scrambled; no headings; tables become words | One Document per page, so citations have page numbers |
| **DOCX** | Paragraphs and tables are stored separately | Walk the body **in reading order**; headings → `#`, tables → Markdown tables |
| **HTML** | Most of the page is not content (nav, scripts, footer) | Remove noise tags, keep `h1–h4`, `p`, `li`, `table` |
| **CSV / tables** | Cutting by characters splits rows and loses column names | One Document **per row**, written as `column: value` lines |
| **Markdown** | Already structured | Read as is |

The trick that ties them together: **every loader writes structure as Markdown headings.**
Then one structure-aware chunker works for DOCX, HTML and Markdown alike.

## 🛠️ 2.3 The loader registry: [app/ingestion/loaders.py](../../app/ingestion/loaders.py)

```python
LOADERS = {
    ".md": load_text,   ".txt": load_text,
    ".pdf": load_pdf,
    ".docx": load_docx,                      # python-docx
    ".html": load_html, ".htm": load_html,   # BeautifulSoup
    ".csv": load_csv,
}
```

Supporting a new format = **one function + one line**. `load_file()` looks the extension up,
`SUPPORTED` (used by the UI's upload box) is simply `set(LOADERS)`, and an unsupported file fails
loudly instead of being skipped in silence.

## 🎓 2.4 Chunking strategies

| Strategy | How it cuts | Strength | Weakness |
|---|---|---|---|
| **Fixed-size** | Every N characters | Simple, predictable | Cuts words, sentences and tables in half |
| **Recursive** | Paragraphs → lines → words, until it fits | Readable chunks, works on any text | Ignores the document's sections |
| **Semantic** | Where the *meaning* changes (embedding distance between sentences) | Topic-pure chunks | Needs embeddings to chunk: slower, costs money |
| **Structure-aware** | By heading, then recursive inside long sections | Keeps sections and tables together; labels each chunk | Needs structure (headings) |

**Chunk size and overlap trade off:**
- **Small chunks** (200–400 chars) match precisely, but may miss context ("24 days" of *what*?).
- **Large chunks** (1,000+) carry context, but dilute the match and fill the prompt with noise.
- **Overlap** (10–20%) keeps a sentence that crosses a boundary whole in at least one chunk.

There is no universal best: **measure on your own questions** (2.8).

## 🛠️ 2.5 A configurable chunker: [app/ingestion/chunker.py](../../app/ingestion/chunker.py)

```python
STRATEGIES = {"fixed": split_fixed, "recursive": split_recursive, "markdown": split_markdown}

def split_documents(docs, chunk_size, chunk_overlap, strategy="recursive"): ...
```

Choose in `.env`, no code change:

```bash
CHUNK_STRATEGY=markdown        # fixed | recursive | markdown (default)
CHUNK_SIZE=800
CHUNK_OVERLAP=150
```

`split_markdown` uses LangChain's `MarkdownHeaderTextSplitter` to cut by `#`, `##` and `###`,
stores the headings as a `section` label (`"3. Leave Policy > 3.1 Paid Leave"`), then runs the
recursive splitter on any section that is still too long. A table stays inside its section,
so "What is the hotel limit in London?" retrieves the **whole** table, header row included.

> Semantic chunking is left as an exercise: it needs the embedding model *during* chunking
> (`langchain_experimental.text_splitter.SemanticChunker`). Add it as a fourth strategy.

## 🎓 2.6 Metadata design

Metadata is everything stored **with** a chunk besides its text and vector. Decide it up front:
adding a field later means re-ingesting everything.

| Key | Set by | Example | Used for |
|---|---|---|---|
| `source` | loaders | `northwind_offices.csv` | Citations, filtering, deleting a file's chunks |
| `file_type` | loaders | `docx` | Filtering, debugging |
| `title` | loaders (DOCX, HTML) | `Northwind Labs: Benefits FAQ` | Friendlier citations |
| `page` | PDF loader | `3` (0-based → shown as "Page 4") | Citations |
| `row` | CSV loader | `2` | Citations |
| `section` | markdown chunker | `Health insurance` | Citations, and better matches |
| `start_index` | chunker | `1840` | Stable chunk ids |
| `ingested_at` | pipeline | `2026-12-12` | Freshness, finding stale chunks |

Fields we **don't** have yet but a real system often needs: `owner` / `department` (who may see
it, Section 11), `effective_date` / `version` (which policy is current), `language`.
Section 3 uses metadata to **filter** searches (e.g. only `file_type == "pdf"`).

## 🛠️ 2.7 Citations that say *where*: [app/ingestion/metadata.py](../../app/ingestion/metadata.py)

One function turns metadata into a label, used by the prompt, the CLI and the UI alike:

```python
source_label({"source": "handbook.md", "section": "3. Leave Policy > 3.1 Paid Leave"})
# 'handbook.md — 3. Leave Policy > 3.1 Paid Leave'
source_label({"source": "policy.pdf", "page": 3})        # 'policy.pdf — Page 4'
source_label({"source": "northwind_offices.csv", "row": 3})  # 'northwind_offices.csv — Row 3'
```

The model now sees `[1] (source: northwind_benefits_faq.html — Health insurance)`, and the
**Retrieved Sources** box in the UI shows the same label.

## 🛠️ 2.8 Experiment: [scripts/compare_chunking.py](../../scripts/compare_chunking.py)

The question set [data/eval/chunking_questions.json](../../data/eval/chunking_questions.json) has 12
questions, each with a piece of text that **must** be in a retrieved chunk for the answer to be possible.

```bash
uv run python scripts/compare_chunking.py                    # all strategies, your .env settings
uv run python scripts/compare_chunking.py --chunk-size 300   # try other sizes
uv run python scripts/compare_chunking.py --top-k 1          # the strictest test
```

```
strategy   chunks avg chars max chars  hit rate    MRR
fixed          18       537       800       ..%   ....
recursive      17       516       795       ..%   ....
markdown       33       252       486       ..%   ....
```

- **Hit rate:** the share of questions whose answer text was in the top-k chunks.
- **MRR** (mean reciprocal rank): 1.0 if the answer was always the *first* chunk, 0.5 if second…

This checks **retrieval only**, not the final answer. It is cheap (embeddings only, no LLM
calls), so you can run it after every change. Section 12 evaluates full answers.

---

## 🛠️ What changed in the code

```
app/
├── config.py                ← + CHUNK_STRATEGY
├── ingestion/
│   ├── loaders.py           ← registry; + DOCX, HTML, CSV; headings as Markdown; tables as tables
│   ├── chunker.py           ← fixed / recursive / markdown strategies
│   ├── metadata.py          ← NEW: the metadata keys, and source_label() for citations
│   └── pipeline.py          ← chunk_path() (chunk without storing) + ingested_at
├── generation/prompts.py    ← context labels show the section
└── cli.py                   ← + `inspect`; sources show the section
ui/streamlit_app.py          ← uploads DOCX/HTML/CSV; sources show the section
ui/architecture.py           ← the "🏗️ Architecture" view, updated for Section 2
scripts/compare_chunking.py  ← NEW: the chunking experiment
data/sample/                 ← + travel policy (.docx), benefits FAQ (.html), offices (.csv)
data/eval/                   ← NEW: questions for the experiment
tests/test_ingestion.py      ← NEW: loaders, strategies, metadata, experiment (offline)
```

---

## ▶️ Try it

```bash
uv sync                                          # installs python-docx and beautifulsoup4

# Look at the chunks first (free, no API key)
uv run python -m app.cli inspect -n 10
uv run python -m app.cli inspect data/sample/northwind_offices.csv

# Compare strategies
uv run python scripts/compare_chunking.py

# Rebuild the vector store with the new loaders and chunking, then chat
uv run python -m app.cli reset
uv run python -m app.cli ingest
uv run streamlit run ui/streamlit_app.py
#   → "🏗️ Architecture" at the top shows what changed from Section 1

uv run pytest -q
```

> **Changed `CHUNK_STRATEGY` or `CHUNK_SIZE`? Run `reset` before `ingest`.** New settings give new
> chunk ids, so the old chunks would stay in the store next to the new ones.

Questions to try (each needs one of the new files):
- *What is the hotel limit per night in London?* (a table inside a Word file)
- *Who manages the Berlin office, and is there parking?* (one CSV row)
- *How much does the Plus health plan cost per month?* (an HTML table)
- *Are minibar items reimbursed?* (a bullet list in a Word file)
- *What's the meal allowance on business trips, and the hotel cap in Singapore?* (two files)

Check the **Retrieved Sources** box: each source now shows its section or row.

## ✍️ Exercises

1. Run `compare_chunking.py` with `--chunk-size 200`, `800` and `1500`. Which size wins for each strategy? What happens to the table questions with `fixed`?
2. Run with `--top-k 1`. Which questions fail for every strategy? Read their chunks with `inspect`.
3. Add a **semantic** strategy with `SemanticChunker`. It needs embeddings, so how will you change `split_documents()`'s signature without breaking the other strategies?
4. Add an `.xlsx` loader (one Document per row, one sheet = one `section`). Only `loaders.py` and a test should change.
5. Add `owner` metadata: read `Owner: HR` from the first lines of a Markdown file. Where should that code live?
6. Re-ingesting a **changed** file leaves its old chunks behind (their ids no longer match). Make `ingest()` delete a file's old chunks first. (Hint: Chroma's `get(where={"source": ...})`.)

## ⏭️ Still missing

Better chunks and metadata are stored, but the vector store is still a local Chroma folder, and we
can't **filter** by metadata yet.
**Next:** 03 · Vector databases → `git checkout 03-vector-databases`
