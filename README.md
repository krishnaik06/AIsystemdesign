# AI System Design: From RAG Chatbot to Production

Build **DocuMind**, a chatbot that answers questions about your documents, one step at a time.
We start with a tiny RAG script, grow it into a clean modular application, add advanced features,
and finally make it production-ready (evaluation, security, observability, deployment).

Full course outline: **[syllabus.md](syllabus.md)**

---

## 1. How this repository works

The course is organized as **one project that grows over time**. Every section lives on its own git branch,
and every branch **builds on top of the previous one**:

```
main ──► section-01-setup ──► section-02-llm-foundations ──► section-03-naive-rag ──► ...
         (project skeleton)    (tokens & embeddings demos)    (first working chatbot, v0.1)
```

| Branch | What you get | Milestone |
|---|---|---|
| `main` | Syllabus and this guide | – |
| `section-01-setup` | Project skeleton, `uv` setup, central config | – |
| `section-02-llm-foundations` | Token, cost & embedding experiments | – |
| `section-03-naive-rag` | Naive one-file RAG → refactored modular RAG chatbot (CLI) | **v0.1** |
| *more sections coming* | See [syllabus.md](syllabus.md) | v0.2 … v1.0 |

**To follow along:**

```bash
git clone https://github.com/krishnaik06/AIsystemdesign.git
cd AIsystemdesign
git checkout section-01-setup        # start here
# ...watch the lectures, read sections/01-*/README.md, run the code...
git checkout section-02-llm-foundations   # move on when ready
```

**To see exactly what changed in a section:**

```bash
git diff section-02-llm-foundations section-03-naive-rag --stat
```

---

## 2. Where things are

```
.
├── README.md            ← you are here (the map)
├── syllabus.md          ← the full course outline
├── sections/            ← lecture notes + hands-on scripts, one folder per section
│   ├── 01-introduction-and-setup/
│   ├── 02-llm-building-blocks/
│   └── 03-naive-rag/
├── app/                 ← the DocuMind application (grows every section)
├── scripts/             ← small helper scripts (e.g. check your setup)
├── data/sample/         ← sample documents to chat with
├── pyproject.toml       ← dependencies (managed by uv)
└── .env.example         ← copy to .env and add your API key
```

**Rule of thumb:**
- `sections/XX-*/README.md` = **theory + what we build + exercises** for that section.
- `app/` = **the real product code**. Each section adds or upgrades a few modules.

---

## 3. Quick start

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/), an OpenAI API key (or [Ollama](https://ollama.com) for free local models).

```bash
# 1. Install dependencies into a local .venv
uv sync

# 2. Configure
cp .env.example .env          # then put your OPENAI_API_KEY in .env

# 3. Check everything works
uv run python scripts/check_setup.py
```

From section 3 onwards you can chat with your documents:

```bash
uv run python -m app.cli ingest data/sample     # documents → chunks → vectors
uv run python -m app.cli chat                   # ask questions
```

---

## 4. How the application flows (big picture)

DocuMind has two flows. Keep this picture in mind; every section improves one of the boxes.

```mermaid
flowchart LR
    subgraph Ingestion ["1 · Ingestion (offline)"]
        A[Files: PDF / MD / TXT] --> B[Loaders] --> C[Chunker] --> D[Embedder] --> E[(Vector Store)]
    end
    subgraph Query ["2 · Query (online, per question)"]
        Q[User question] --> R[Retriever] --> G[Generator: prompt + LLM] --> ANS[Answer + sources]
    end
    E -. similar chunks .-> R
```

| Step | Module | Job |
|---|---|---|
| Load | `app/ingestion/loaders.py` | Read files into `Document` objects (text + metadata) |
| Chunk | `app/ingestion/chunker.py` | Split documents into small overlapping `Chunk`s |
| Embed | `app/providers/embeddings/` | Turn text into vectors |
| Store | `app/providers/vectorstore/` | Save vectors and search them |
| Retrieve | `app/retrieval/retriever.py` | Find the chunks most similar to the question |
| Generate | `app/generation/` | Build the prompt and call the LLM |
| Orchestrate | `app/services/chat_service.py` | Wire everything together: one `ask()` method |

### The one design pattern used everywhere

Every outside service (LLM, embeddings, vector DB) sits behind a **small base class**.
The rest of the code only talks to the base class, so swapping OpenAI → Ollama or Chroma → Qdrant
is a **one-line change in `.env`**, with no other code edits.

```
app/providers/llm/
├── base.py          ← BaseLLM: "anything with a generate() method"
├── openai_llm.py    ← one implementation
├── ollama_llm.py    ← another implementation
└── __init__.py      ← get_llm(settings): picks one based on config
```

---

## 5. Suggested study loop for each section

1. Read the section's `README.md` (theory first).
2. Watch the lecture videos.
3. Run the code and break things on purpose.
4. Do the exercises at the end of the section README.
5. `git checkout` the next branch and compare with `git diff`.

Happy building! 🚀
