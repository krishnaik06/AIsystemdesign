# 01 · Basic RAG: a Working Chatbot, End to End

**Where it fits:** the first working product. We build the whole pipeline,
**Load → Chunk → Embed + Store → Retrieve → Generate**, with a CLI and a browser UI.
Every later section improves one piece of it. 🏷️ This is **v0.1**.

## The problem

LLMs don't know **your** documents. They were trained before your handbook was written,
they've never seen your private files, and when they don't know, they often make something up.

**RAG (Retrieval-Augmented Generation)** fixes this without retraining the model:
find the most relevant pieces of your documents, and put them into the prompt.

```mermaid
flowchart LR
    subgraph Offline ["Ingestion: once per document"]
        A[Files] --> B[Chunk] --> C[Embed] --> D[(Vector store)]
    end
    subgraph Online ["Every question"]
        Q[Question] --> R[Retrieve top-k chunks] --> G[Prompt + LLM] --> ANS[Answer + sources]
    end
    D -.-> R
```

**Why RAG and not fine-tuning?** RAG is cheap, uses fresh data (re-ingest a file and it's updated),
and can cite sources. Fine-tuning is for changing a model's *style or behaviour*, not for teaching it facts.

## Lectures

| # | Lecture | Type |
|---|---|---|
| 1.1 | What we'll build, and what "AI system design" means | 🎓 |
| 1.2 | RAG in one picture | 🎓 |
| 1.3 | Setup: uv, OpenRouter key, `.env`, `config.py`, `check_setup.py` | 🛠️ |
| 1.4 | RAG in one file with LangChain (`naive_rag.py`) | 🛠️ |
| 1.5 | Why a single file breaks down | 🎓 |
| 1.6 | LangGraph basics: state, nodes, edges | 🎓 |
| 1.7 | Refactor: providers, ingestion, retrieval, generation, graph | 🛠️ |
| 1.8 | Routing: chat and general questions vs document questions, and chat history | 🛠️ |
| 1.9 | The CLI and the Streamlit chat UI | 🛠️ |
| 1.10 | Testing the whole flow offline, and CI | 🛠️ |

---

## 🎓 1.1 What is AI system design?

Calling an LLM is **one line of code**. A real AI product needs answers to many more questions,
and this course answers them one section at a time:

| Question | Topic | Section |
|---|---|---|
| How do we answer well from messy documents? | Ingestion, vector DBs, retrieval | 2–5 |
| How do other apps use it? Does it remember the chat? | API, UI, memory | 6–8 |
| Can it decide *how* to answer (search the web, query a DB)? | Agentic RAG | 9 |
| How do we know answers are correct? | Evaluation | 12 |
| Can a user trick the bot? | Guardrails | 14 |
| What does each answer cost, and how fast is it? | Performance and cost | 15 |
| What is happening in production? | Observability | 16 |
| What if 10,000 users arrive, or OpenAI is down? | Scaling, reliability | 17–18 |
| How do we ship it? | Docker, CI/CD, cloud | 19 |

---

## 🛠️ 1.3 Setup

```bash
# Install uv  (Windows PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
#            (macOS / Linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

uv sync                                     # install everything into .venv
# Create .env in the project root and set OPENROUTER_API_KEY.
uv run python scripts/check_setup.py        # ✅ / ❌ for Python, .env, key, and a test call
```

**One place for settings: [app/config.py](../../app/config.py).** No `os.getenv()` scattered around the code:
- **Type-checked:** `TEMPERATURE=very hot` fails at start-up with a clear error.
- **Defaults in one place:** model, chunk size, top-k and so on.
- **Secrets stay secret:** the key lives in `.env` (git-ignored), and `SecretStr` prints it as `**********`.

---

## 🛠️ 1.4 RAG in one file: [naive_rag.py](naive_rag.py)

About 60 lines, top to bottom:

| Step | LangChain piece |
|---|---|
| 1. Load | read `.md` files → `Document(page_content, metadata)` |
| 2. Chunk | `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)` |
| 3. Embed + store | `InMemoryVectorStore.from_documents(chunks, embeddings)` using the OpenRouter-configured client |
| 4. Retrieve | `vector_store.as_retriever(search_kwargs={"k": 4})` |
| 5. Generate | `ChatPromptTemplate` → `ChatOpenAI` (`prompt \| llm`) |

**Key ideas in one line each:**
- **Chunk:** LLM prompts have limited room, and small focused pieces are easier to match than whole files.
- **Overlap:** a sentence cut in half at a chunk boundary still appears whole in one of the two chunks.
- **Embedding:** text → a list of numbers where *similar meaning = nearby vectors*. So "holidays" finds "paid leave".
- **`prompt | llm`:** LangChain's pipe syntax. The output of the left side goes into the right side.

## 🎓 1.5 Why a single file breaks down

| Problem in `naive_rag.py` | Consequence |
|---|---|
| Vectors live in memory | Every start re-embeds every document: slow, and you pay again |
| Settings hard-coded | A different model or chunk size means editing code |
| Everything at module level | Nothing can be tested without calling OpenRouter |
| Load, retrieve and answer tangled together | Improving retrieval later means rewriting the whole file |

## 🎓 1.6 LangGraph basics

LangGraph builds an app as a **graph**:

| Concept | Meaning | In DocuMind |
|---|---|---|
| **State** | A shared dict that flows through the graph | `ChatState`: `question`, `history`, `route`, `documents`, `answer` |
| **Node** | A function `state → updates` | `retrieve`, `generate` |
| **Edge** | "after this node, run that one" | `retrieve → generate` |
| **Conditional edge** | "after this node, a function picks the next one" | after `route`: go to `chat` **or** `retrieve` |

```mermaid
flowchart LR
    S((START)) --> RT{route<br/>documents needed?}
    RT -- chat --> C[chat<br/>small talk + general answers] --> E((END))
    RT -- documents --> R[retrieve<br/>question → chunks] --> G[generate<br/>chunks → cited answer] --> E
```

**Why route?** Users don't only ask about the documents. *"Hi!"*, *"thanks"*, *"my name is Asha"* or a
general question like *"What is machine learning?"* or *"Write a polite out-of-office message"* shouldn't
trigger a document search (which would answer *"I don't know based on the documents"*). The `route` node asks
the LLM to label each message:

| Route | Examples | Answered by |
|---|---|---|
| `chat` | greetings, thanks, *"what's my name?"*, general knowledge, coding, writing help | the LLM's own knowledge |
| `documents` | anything that depends on **this company**: leave, laptops, policies, offices | only the retrieved chunks, with citations |

**When unsure, it picks `documents`:** an extra search is safer than an invented answer. And the chat prompt
forbids inventing company facts, so *"How many leave days do I get?"* never gets a made-up general answer.

**Chat history:** the UI and the CLI pass the conversation so far (`history`) into the graph. The last
10 messages are added to every prompt, so the bot remembers your name and understands *"Can I carry
them forward?"* after a question about leave.

Why a graph for so few steps? Because it **grows**. Later sections add nodes and edges without rewriting the existing ones:

```
v0.1:   START → route ─┬─► chat ─────────────────────────────► END
                       └─► retrieve → generate ──────────────► END
v0.3:   START → route ─┬─► chat
                       └─► rewrite_question → retrieve → generate → END
v0.4:   START → route ─┬─► chat
                       ├─► retrieve → grade_documents ─┬─► generate → END
                       └─► web_search ─────────────────┘
```

---

## 🛠️ 1.7–1.10 What you build

```
app/
├── config.py                ← all settings, read from .env
├── providers/               ← ONE factory function per outside service
│   ├── llm.py               ←   get_llm()          → ChatOpenAI
│   ├── embeddings.py        ←   get_embeddings()   → OpenAIEmbeddings
│   └── vectorstore.py       ←   get_vector_store() → Chroma, saved on disk
├── ingestion/
│   ├── loaders.py           ← .md / .txt / .pdf → Documents (PDF: one per page)
│   ├── chunker.py           ← split_documents()
│   └── pipeline.py          ← ingest() = load → chunk → store, with stable chunk ids
├── retrieval/
│   └── retriever.py         ← get_retriever()
├── generation/
│   ├── prompts.py           ← router, chat and RAG prompts; numbered context for citations
│   └── generator.py         ← classify_question(), chat_reply(), generate_answer()
├── graph/
│   ├── state.py             ← ChatState
│   ├── nodes.py             ← route, chat, retrieve, generate (+ pick_route for the branch)
│   └── builder.py           ← build_graph() + create_graph(settings)
└── cli.py                   ← ingest / ask / chat / reset
ui/streamlit_app.py          ← browser chat UI: upload files, chat, see sources and response time
ui/architecture.py           ← the "🏗️ Architecture" view: diagrams, settings, what changed
.streamlit/config.toml       ← the UI theme (dark, gold accents)
scripts/check_setup.py       ← checks your setup
data/sample/                 ← two fictional company documents to chat with
tests/                       ← everything tested OFFLINE with fake models
.github/workflows/ci.yml     ← lint + tests on every push
```

### How a question flows through the code

```
Streamlit chat box  or  cli.py chat
  └─ graph.invoke({"question": "How many leave days?", "history": [...]})   graph/builder.py
       ├─ route node → classify_question(...)            graph/nodes.py → generation/generator.py
       │     state["route"] = "documents"                 ("Hi!" would give "chat" → chat node → END)
       ├─ retrieve node → retriever.invoke(question)     graph/nodes.py → retrieval/retriever.py → Chroma
       │     state["documents"] = [4 chunks]
       └─ generate node → generate_answer(...)           graph/nodes.py → generation/generator.py
             RAG_PROMPT + history + format_context(documents) → ChatOpenAI
             state["answer"] = "You get 24 days of paid leave [1]."
```

### Design decisions worth noticing

| Decision | Why |
|---|---|
| **Factories in `providers/`** | Changing a model or vector DB touches one function, not the whole app |
| **Stable chunk ids** (hash of source + position + text) | Re-ingesting a file overwrites its chunks instead of duplicating them |
| **Numbered context `[1] (source: …)`** | The model can cite sources, and users can check them |
| **"I don't know based on the documents"** | Reduces hallucination when retrieval finds nothing useful |
| **Node factories** (`make_retrieve_node(retriever)`) | Each node gets exactly what it needs, so tests can pass in fakes |
| **`build_graph()` vs `create_graph()`** | One wires *any* components (tests); the other wires the *real* ones (app) |
| **A thin UI** | Streamlit only shows things. The CLI and the UI call the same graph |
| **Tests use fake models** | `uv run pytest` is free, fast and needs no API key, locally and in CI |

---

## ▶️ Try it

```bash
# The one-file version
uv run python sections/01-basic-rag/naive_rag.py

# The browser UI → click "Process Documents" (no files selected = sample docs), then chat
uv run streamlit run ui/streamlit_app.py
#   → switch to "🏗️ Architecture" at the top to see how this section is built

# The CLI
uv run python -m app.cli ingest                      # loads data/sample
uv run python -m app.cli ask "How many days of paid leave do I get?"
uv run python -m app.cli chat

# Tests (no API key needed) and lint
uv run pytest -q
uv run ruff check .
```

Questions to try:
- *How many days of paid leave do I get?* (answer in the handbook)
- *Can I paste customer data into ChatGPT?* (answer in the IT policy)
- *What's the laptop replacement policy, and who do I call if mine is stolen?* (needs **both** documents)
- *What is the CEO's favourite colour?* (should say **I don't know**)
- *Hi! I'm Asha.* then later *What's my name?* (small talk: no sources, but it remembers)
- *What is the difference between a list and a tuple in Python?* (a general question: answered directly, no sources)
- *How many annual leaves do I get?* then *Can I carry them forward?* (a follow-up that uses the history)

## ✍️ Exercises

1. Upload one of your own PDFs in the UI and ask about it. Do the sources show page numbers?
2. Click **Process Documents** twice. Why doesn't the chunk count double? (Hint: `chunk_id()`.)
3. Set `TOP_K=1` in `.env` and restart. Which of the questions above get worse? Why?
4. Set `CHUNK_SIZE=200`, clear the vector store, and load again. Compare the answers. (Section 2 studies this properly.)
5. Add a node `log_question` between `START` and `route` that prints the question. Only `nodes.py` and `builder.py` should change.
6. Make the router stricter: change `ROUTER_SYSTEM` in `prompts.py` so questions about *you* ("what can you do?") go to `chat`. Which test would you add?

## ⏭️ Still missing

The bot works, but **quality is untested**: only `.md`, `.txt` and `.pdf` files load, chunking is one-size-fits-all, and chunks carry little metadata.
**Next:** 02 · The ingestion pipeline in depth → `git checkout 02-ingestion`
