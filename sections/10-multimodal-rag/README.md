# 10 · Multi-modal and multi-source RAG

**Where it fits:** Up to Section 9, a PDF was a stream of words. A table came out as loose
numbers ("Europe 1,140 1,180 1,260…"), and a chart was invisible: its numbers are pixels, so
no text layer had them. Company data that lives in spreadsheets fared no better: the bot could
only search it row by row. This section makes DocuMind read **what is on the page**, and put
each kind of data **where it can be answered best**:

- **tables** in PDFs are found by their layout and stored as tables, never cut mid-row;
- **images** (charts, diagrams, image files) are described by a vision model, and the
  description is what gets searched. The UI shows the picture next to the answer;
- **structured data** (CSV files) becomes SQL tables, so "how much did Sales spend on travel?"
  is one `SUM`, not a search;
- and **GraphRAG** is explained, with a small demo: when facts are *linked* rather than similar.

```mermaid
flowchart LR
    P["PDF page"] --> L{"pdfplumber<br/>(layout)"}
    L --> T["text<br/>(without the tables)"]
    L --> TB["each table<br/>→ Markdown + caption"]
    P --> I["each image<br/>(pypdf → PNG)"]
    I --> V["vision model:<br/>a description"]
    F["image files<br/>.png .jpg"] --> V
    T --> C["chunks<br/>content_type: text · table · image"]
    TB --> C
    V --> C
    C --> S[("vector store")]
    CSV["data/database/*.csv"] --> DB[("SQLite<br/>one table per CSV")]
    style L fill:#3a3220,stroke:#D4A537
    style TB fill:#3a3220,stroke:#D4A537
    style V fill:#3a3220,stroke:#D4A537
    style DB fill:#3a3220,stroke:#D4A537
```

See what changed:

```bash
git diff 09-agentic-rag 10-multimodal-rag --stat
git diff 09-agentic-rag 10-multimodal-rag -- app/ingestion/ app/tools/database.py prompts/
```

## Lectures

| # | Lecture | Type |
|---|---|---|
| 10.1 | Multi-modal RAG: three ways to search what isn't text | 🎓 Theory |
| 10.2 | Tables in PDFs: finding them by layout | 🛠️ Code |
| 10.3 | Chunking tables: whole rows, caption and header repeated | 🛠️ Code |
| 10.4 | Images: a vision model describes them at ingestion | 🛠️ Code |
| 10.5 | Showing the source: 📊 tables and 🖼️ pictures, and a filter by kind | 🛠️ Code |
| 10.6 | Multi-source RAG: which data goes where | 🎓 Theory |
| 10.7 | Text-to-SQL over more data: CSV files as tables, values in the schema | 🛠️ Code |
| 10.8 | One question, several sources: router v3 and agent v2 | 🛠️ Code |
| 10.9 | GraphRAG and knowledge graphs: concepts, and when they help | 🎓 Theory + demo |
| 10.10 | Testing multi-modal ingestion offline | 🛠️ Code |

---

## 🎓 10.1 Multi-modal RAG: three ways to search what isn't text

A chart, a scanned form or a diagram has no words to embed. There are three ways to make it
searchable:

| Approach | How | Good | Costs |
|---|---|---|---|
| **Describe, then embed** (this section) | At ingestion, a vision model writes what the image shows; the text is embedded like any chunk | Works with the vector store, BM25, reranker and prompts you already have. Descriptions are readable and can be checked | One vision call per image, once. Whatever the description leaves out is lost |
| **Multi-modal embeddings** | A model such as CLIP puts images and text in the same vector space; search images by text directly | No description step; finds "a photo of a red car" | A second kind of vector, a second index. Weak on charts and numbers |
| **Page images at answer time** | Embed whole page *screenshots* (e.g. ColPali); give the retrieved pages, as images, to a vision LLM | Nothing is lost in parsing: layout, tables and charts as they are | Vision calls on every question: slower and dearer. Harder to cite and check |

DocuMind uses the first: it fits everything built so far, and the description doubles as an
explanation of what was found. The other two are worth knowing for collections that are
mostly images (photos, scanned archives) or where layout carries meaning (forms, slides).

**Tables are a parsing problem, not a model problem.** The numbers are in the PDF's text, but
in the wrong shape. Fix the shape at ingestion and every later step benefits.

## 🛠️ 10.2 Tables in PDFs: finding them by layout

A PDF doesn't say "this is a table". It says "draw `1,140` at x=210, y=268". `pypdf` (Section 2)
reads those characters in order, and a table becomes a list of words. **pdfplumber** keeps
every character's position, so it can find the ruled lines and aligned columns that make a
table ([app/ingestion/loaders.py](../../app/ingestion/loaders.py)):

```python
for i, page in enumerate(pdf.pages):
    found = page.find_tables()                           # by the lines and alignment
    text = page.filter(outside_tables).extract_text()    # the page WITHOUT the tables
    ...
    for table in found:
        rows = table.extract()                           # [["Region", "Q1", ...], ...]
        caption = caption_above(page, table.bbox[1])     # "Table 1: Revenue by region..."
        Document(f"{caption}\n\n{markdown_table(rows)}",
                 metadata={..., "content_type": "table", "table": number})
```

- The table's characters are **removed from the page text**, so its numbers aren't stored twice.
- The **caption** (the line just above it) travels with the table: "| Europe | 1,140 |" means
  nothing without "Revenue by region and quarter, in thousands of US dollars".
- `PDF_PARSER=text` keeps Section 2's loader, so you can compare:

```bash
uv run python -m app.cli inspect data/sample/northwind_annual_report_2026.pdf --content-type table
PDF_PARSER=text uv run python -m app.cli inspect data/sample/northwind_annual_report_2026.pdf
```

pdfplumber finds tables drawn with lines best. Tables made of aligned text only, or scanned
pages, need more (its `text` strategy, or OCR / a layout model such as Docling or Unstructured).

## 🛠️ 10.3 Chunking tables: whole rows, caption and header repeated

The Section 2 splitters cut text by characters. Cut a table that way and you get half a row,
or rows without their column names. So tables and image descriptions **skip the text
strategy** ([app/ingestion/chunker.py](../../app/ingestion/chunker.py)):

```python
def split_table(doc, chunk_size):
    """A long Markdown table → pieces of whole rows, each with the header again."""
```

```
Table 3: Desks                    Table 3: Desks
| Office | Desks |                | Office | Desks |
| --- | --- |                     | --- | --- |
| Office 01 | 10 |      ...       | Office 25 | 250 |
| Office 02 | 20 |                | Office 26 | 260 |
```

An image description is never cut, whatever its length: half a description of a chart is
worse than none.

## 🛠️ 10.4 Images: a vision model describes them at ingestion

With `IMAGE_DESCRIPTIONS=llm`, every image is sent to a vision model once, when the file is
ingested ([app/generation/generator.py](../../app/generation/generator.py)):

```python
def describe_image(llm, image: bytes, mime: str, context: str) -> str:
    url = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
    message = HumanMessage(content=[
        {"type": "text", "text": DESCRIBE_IMAGE.human.format(context=context)},
        {"type": "image_url", "image_url": {"url": url}},
    ])
    reply = llm.invoke([SystemMessage(DESCRIBE_IMAGE.system), message])
```

- It is the same chat API: a message's content can be a **list** of parts, text and images.
- The prompt ([prompts/describe_image.v1.yaml](../../prompts/describe_image.v1.yaml)) asks for
  **every number and label**, with what it belongs to ("Berlin 2026: 73"), because people will
  search for them. It answers `SKIP` for logos and dividers.
- The model also gets the **page's text** as context, so it knows "Figure 2" is the engagement
  survey.
- Images under 100 px are skipped (icons); big ones are shrunk to 1024 px first (fewer tokens).
- Each image is saved to `IMAGE_DIR` (`storage/images/`), so the UI can show it.
- `.png` and `.jpg` files work the same way: upload an org chart, ask who reports to whom.
- `VISION_MODEL` picks another model for this step; empty = `LLM_MODEL` (`gpt-4o-mini` reads
  images). The model is created only when the first image needs it.

The sample report ([data/sample/northwind_annual_report_2026.pdf](../../data/sample/northwind_annual_report_2026.pdf))
has two charts whose numbers are **only in the images**. Ask "Which office's engagement score
fell in 2026?" with `IMAGE_DESCRIPTIONS=off`, then with `llm` (re-ingest in between).

> **Privacy:** images are sent to OpenAI like any prompt. A scanned passport in an uploads
> folder would be too. Use `IMAGE_DESCRIPTIONS=off` where that must not happen.

## 🛠️ 10.5 Showing the source: 📊 tables and 🖼️ pictures, and a filter by kind

Every chunk now carries `content_type`: `text`, `table` or `image`, plus `table` / `figure`
numbers for citations: `northwind_annual_report_2026.pdf — Page 2 — Figure 1`.

- **API:** each source has `content_type` and, for images, `image` (a file name).
  `GET /images/{name}` returns the PNG (only files in `IMAGE_DIR`; a name can't climb out of it).
- **UI:** under "All retrieved passages", a table is rendered as a table and an image shows the
  picture itself, so the user can check the description against the chart.
- **Filter by kind:** the sidebar's **Only these passages** (and the CLI's `--content-type`,
  and the API's `filters.content_type`) searches only tables, only images or only text. It is
  Section 3's metadata filter, with one more key.

## 🎓 10.6 Multi-source RAG: which data goes where

Not all company knowledge is prose. Put each kind where a question about it is answered best:

| Data | Store it in | Because questions about it are... | Example |
|---|---|---|---|
| Policies, guides, reports | **Vector store** (text, tables, figures) | about meaning: find the passage that says it | "Can I fly business class?" |
| Records: claims, people, budgets | **SQL** | about counting, adding up, ranking, filtering | "How much did Sales spend on travel?" |
| The outside world, changing | **Web search** | about what is true today | "EUR to USD today?" |
| Linked facts (who reports to whom) | SQL joins, or a **graph** (10.9) | about relationships, several hops | "Who heads the team Tom is in?" |

The test: **would the answer need all the rows?** "Total travel spending" needs all 300 claims.
Vector search returns the top 4 chunks: it can't add up what it didn't retrieve. Section 2's
`northwind_offices.csv` is fine as chunks (5 rows, each a fact); 300 claims are not.

## 🛠️ 10.7 Text-to-SQL over more data: CSV files as tables, values in the schema

**Every CSV file in `data/database/` becomes a table** when the database is built
([app/tools/database.py](../../app/tools/database.py)). Section 10 adds two:
`expense_claims.csv` (300 claims: employee, date, category, amount, status) and `budgets.csv`
(each department's 2026 budget per category).

```python
def load_csv_table(connection, path):
    """One CSV file → one table named after the file (expense_claims.csv → expense_claims)."""
    # column types from the values: INTEGER, then REAL, else TEXT
```

- The database is **rebuilt by itself** when a file in `data/database/` is newer than it.
- File and column names go into SQL, so only plain names are accepted (`total sales` is refused).

**More tables make text-to-SQL harder.** The classic mistake is a WHERE clause that matches
nothing: `category = 'Travel'` when the data says `'travel'`, or `'trips'`. So the schema the
LLM reads now says **which values each short text column holds**, and how many rows each table
has:

```sql
CREATE TABLE expense_claims (
    -- loaded from data/database/expense_claims.csv
    id INTEGER, employee_id INTEGER, claim_date TEXT, category TEXT, amount_usd REAL, status TEXT
)
-- 300 rows
-- values of category: 'client entertainment', 'equipment', 'lodging', 'meals', 'training', 'travel'
-- values of status: 'approved', 'pending', 'rejected'
```

Columns with many values (names, dates) are not listed: that would flood the prompt.
`PRAGMA table_info` would give the column types, but wall 3 refuses every PRAGMA, even ours, so
`describe_table` asks the data instead (`typeof(...)`). The walls stay closed.

[prompts/sql.v2.yaml](../../prompts/sql.v2.yaml) adds the rules that go with it: use listed
values exactly, `SUM` and `ROUND` money, count only approved claims unless asked, compare ISO
dates as text.

With hundreds of tables, even this is too much schema for one prompt. The next steps (not
built here): pick the relevant tables first (by name and description, with embeddings or an
LLM call), and keep a few example questions with their correct SQL as few-shot examples.

## 🛠️ 10.8 One question, several sources: router v3 and agent v2

[prompts/router.v3.yaml](../../prompts/router.v3.yaml) knows the new data: reports with tables
and charts go to `documents`; anything to count or add up over claims and budgets goes to
`database`.

The workflow still picks **one** route per question. A question with a rule **and** a number
("Did Sales stay within its travel budget, and what does the policy allow per hotel night?")
needs two sources. That is the agent's job: [prompts/agent.v2.yaml](../../prompts/agent.v2.yaml)
tells it to call each tool it needs, one part at a time. The answer cites both: a SQL result
and a policy passage.

```bash
uv run python -m app.cli ask "Did Sales stay within its 2026 travel budget, and what does the policy allow per hotel night in London?" --agent --trace
```

## 🎓 10.9 GraphRAG and knowledge graphs: concepts, and when they help

Vector search finds passages that **look like** the question. Some questions need facts that
are **linked**, not similar:

> "Who heads the department of the engineer in Berlin who started in 2024?"

No single passage says that. It takes hops: *engineer in Berlin, 2024* → **Tom Becker** →
*works in* → **Engineering** → *headed by* → **Sofia Rossi**.

A **knowledge graph** stores facts as edges between entities: `(Tom Becker) --works in-->
(Engineering)`. **GraphRAG** builds one from documents (an LLM extracts the triples from every
chunk), then answers by finding the entities named in the question and walking a few hops.
Microsoft's GraphRAG also groups the graph into communities and summarizes each, which helps
with "global" questions such as "What are the main themes across all these reports?".

| | Vector RAG | GraphRAG |
|---|---|---|
| Finds | similar passages | connected facts, several hops away |
| Build cost | embed each chunk | an LLM call per chunk to extract facts, plus entity merging ("Sofia" = "S. Rossi") |
| Keeping it current | re-embed a changed file | re-extract, and fix the edges it touched |
| Good for | "What does the policy say about X?" | multi-hop questions, "how is A connected to B", summaries across a whole collection |

**When it helps:** many entities and relationships spread across documents (contracts and
parties, research and authors, incidents and systems). **When it doesn't:** most company
Q&A, where one passage holds the answer. And if the links already live in a database, as
DocuMind's do, **SQL joins are the graph**: `employees JOIN departments` is a hop.

Try the demo ([scripts/graphrag_demo.py](../../scripts/graphrag_demo.py)):

```bash
uv run python scripts/graphrag_demo.py                                  # free: from the database
uv run python scripts/graphrag_demo.py --ask "What do we know about Lena Hoffmann?" --hops 1
uv run python scripts/graphrag_demo.py --from-documents                 # an LLM call per chunk
```

It prints the facts within two hops of the entities in the question: the context GraphRAG
would hand the LLM. With `--from-documents`, compare how many calls it takes, and how messy
the extracted entities are. That mess is most of the real work in GraphRAG.

## 🛠️ 10.10 Testing multi-modal ingestion offline

[tests/test_multimodal.py](../../tests/test_multimodal.py) runs without a key or network:

- the sample PDF's tables are found, with captions, and their numbers are not in the page text;
- the describer is a plain function that records what it was shown (a PNG, at most 1024 px,
  with the page's text as context); `""` drops the image; icons never reach it;
- `describe_image` sends the picture inside the message (decoded back and compared);
- long tables split between rows; descriptions never split;
- the database builds the CSV tables, lists values in the schema, still refuses PRAGMA, and
  rebuilds when its data changes;
- `GET /images` serves only PNGs from `IMAGE_DIR`; the UI shows tables, pictures and the filter;
- the GraphRAG demo walks two hops, not three.

---

## 🛠️ What changed in the code

```
app/ingestion/
├── loaders.py                   ← LoadOptions · PDFs: pdfplumber tables + page text ·
│                                  images → describe → "Figure n" · + .png .jpg
├── chunker.py                   ← tables split by rows (header repeated) · images kept whole
├── metadata.py                  ← + content_type · table · figure · image ("— Table 1")
└── pipeline.py                  ← load_options(): PDF_PARSER, IMAGE_DESCRIPTIONS, VISION_MODEL
app/generation/generator.py      ← + describe_image(): an image inside the message
app/tools/database.py            ← CSV files → tables · schema with row counts and values ·
                                   rebuilt when data/database/ changes
prompts/                         ← describe_image.v1 · router.v3 · sql.v2 · agent.v2
data/sample/northwind_annual_report_2026.pdf   ← NEW: 2 tables, 2 charts (numbers only in images)
data/database/expense_claims.csv, budgets.csv   ← NEW: more data for text-to-SQL
scripts/make_sample_data.py      ← NEW: how the sample PDF and CSVs were made
scripts/graphrag_demo.py         ← NEW: a knowledge graph, walked hop by hop
app/config.py                    ← + PDF_PARSER · IMAGE_DESCRIPTIONS · VISION_MODEL · IMAGE_DIR
app/providers/llm.py             ← get_llm(settings, model=...)
app/api/                         ← sources[].content_type/image · filters.content_type ·
                                   GET /images/{name}
app/cli.py                       ← --content-type (ask, chat, inspect) · ingest says what it does
ui/                              ← 📊 tables rendered · 🖼️ the picture · "Only these passages"
ui/architecture.py               ← Section 10 · multi-modal and CSV → SQL charts
tests/test_multimodal.py         ← NEW: 28 tests (+ 2 in test_ui.py)
pyproject.toml                   ← + pdfplumber · pillow
```

---

## ▶️ Try it

```bash
uv sync
# New settings in .env.example: copy the "Multi-modal RAG" block into your .env (the defaults work)
uv run python -m app.cli reset                 # the old chunks have no content_type
uv run python -m app.cli ingest                # now also: 2 tables and 2 described charts
uv run python -m app.cli db                    # the database is rebuilt with the CSV tables
```

```bash
uv run python -m app.cli ask "What was revenue in Europe in Q3?" --trace                  # a table
uv run python -m app.cli ask "Which office's engagement score fell in 2026?" --trace      # a chart
uv run python -m app.cli ask "What share of revenue came from enterprise customers?"      # a chart
uv run python -m app.cli ask "How much did each department spend on travel?" --trace     # CSV → SQL
uv run python -m app.cli ask "Which claims are still pending?" --trace
```

Or in the UI (start the API and the UI as in Section 7):

- Ask the chart questions, then open **All retrieved passages**: the chart itself is there,
  under its description.
- Pick **Only these passages → Tables** and ask about revenue.
- Upload a `.png` (a screenshot of a chart or an org chart) and ask about it.
- **Settings → Agentic RAG → Orchestration: agent**, and ask the budget-and-policy question
  from 10.8.
- **🏗️ Architecture**: the multi-modal and CSV → SQL charts.

```bash
uv run pytest -q
```

## ✍️ Exercises

1. Set `PDF_PARSER=text`, re-ingest, and ask "What was revenue in Europe in Q3?" five times.
   Then `layout`. What does the retrieved passage look like in each case?
2. Write `describe_image.v2.yaml` that also writes three questions the image answers. Does
   retrieval of the charts improve? (Section 5's `compare_prompts.py` idea, for ingestion.)
3. Add `data/database/projects.csv` (project, department_id, budget, deadline). Ask about it
   without touching any code. What did the schema tell the LLM?
4. Make the SQL prompt few-shot: three example questions with their correct SQL, in the
   prompt file. Which question that failed before now works?
5. Give the workflow a fan-out: for a question that needs both, run the documents and database
   routes in parallel (LangGraph `Send`) and answer from both. What does it cost when only one
   was needed?
6. Run `graphrag_demo.py --from-documents`. How many entities are the same thing under two
   names? Write a function that merges them.

## ⏭️ Still missing

DocuMind reads text, tables, charts and many tables of data, and the agent combines them. But
every user sees every document and every row: there are no users at all. **Next:** 11 ·
Multi-user and multi-tenant design (authentication, document-level access, one tenant never
sees another's chunks) → `git checkout 11-multi-tenant`
