"""
DocuMind command line.

    uv run python -m app.cli ingest [PATH]    load documents (default: data/sample)
    uv run python -m app.cli inspect [PATH]   show the chunks, without storing them
    uv run python -m app.cli ask "QUESTION"   ask one question
    uv run python -m app.cli chat             interactive chat (remembered: Section 8)
    uv run python -m app.cli stats            what's in the vector store
    uv run python -m app.cli reset            delete everything in the vector store
    uv run python -m app.cli prompts [NAME]   list the prompt files, or show one
    uv run python -m app.cli serve            start the HTTP API (Section 6)

    ask and chat can search only part of the knowledge base:
    uv run python -m app.cli ask "Who manages Berlin?" --source northwind_offices.csv
    uv run python -m app.cli chat --file-type docx html

    Section 4: see each retrieval step, and try other techniques without editing .env:
    uv run python -m app.cli ask "How much PTO do I get?" --trace
    uv run python -m app.cli ask "How much PTO do I get?" --trace --mode vector --reranker none
    uv run python -m app.cli ask "Laptop policy and who to call if stolen?" --transform decompose

    Section 5: answers stream in, with checked citations. Compare prompt versions:
    uv run python -m app.cli prompts rag_answer --version v2
    uv run python -m app.cli ask "What's the dress code?" --prompt v1

    Section 6: the same chatbot as an HTTP API. Open http://localhost:8000/docs
    uv run python -m app.cli serve --reload

    Section 8: chat remembers. Each conversation is saved (SESSION_STORE) and can be resumed:
    uv run python -m app.cli chat --trace            # --trace also shows the memory
    uv run python -m app.cli sessions                # the saved conversations
    uv run python -m app.cli sessions ID             # one of them: summary and window
    uv run python -m app.cli chat --session ID       # carry on where you left off
"""

import argparse
import sys

from app.config import ROOT, get_settings
from app.generation.prompts import PROMPT_DIR, load_prompt, versions
from app.generation.streaming import stream_graph
from app.graph.builder import create_graph
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import chunk_path, ingest
from app.memory import ConversationMemory, Session, SessionNotFound
from app.memory.context import count_tokens
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import clear_vector_store, get_vector_store, stored_metadatas


def format_citations(citations: list[dict]) -> str:
    """One line per citation, with the check: ✓ quote found in the passage, ⚠ not found."""
    marks = {True: "✓", False: "⚠ quote not found in the passage:", None: ""}
    return "\n".join(
        f"  [{c['passage']}] {c['source']}  {marks[c['verified']]}"
        + (f" “{c['quote']}”" if c["quote"] else "")
        for c in citations
    )


def format_sources(documents) -> str:
    """One line per retrieved chunk: [1] handbook.md — Leave > Annual leave."""
    return "\n".join(
        f"  [{i}] {source_label(doc.metadata)}" for i, doc in enumerate(documents, start=1)
    )


def cmd_ingest(path: str) -> None:
    settings = get_settings()
    vector_store = get_vector_store(settings, get_embeddings(settings))
    count = ingest(path, vector_store, settings)
    print(f"✅ Stored {count} chunks from {path} (strategy: {settings.chunk_strategy}"
          f", context: {settings.contextual_chunks})")


def cmd_inspect(path: str, limit: int = 5) -> None:
    """Show how files are chunked, WITHOUT embedding anything (free, no API key)."""
    settings = get_settings()
    chunks = chunk_path(path, settings)
    print(f"{len(chunks)} chunks · strategy {settings.chunk_strategy} · size {settings.chunk_size}"
          f" · overlap {settings.chunk_overlap}\n")
    for chunk in chunks[:limit]:
        print(f"── {source_label(chunk.metadata)}  ({len(chunk.page_content)} chars)")
        print(chunk.page_content[:300].strip(), "\n")


def print_step(node: str, update: dict) -> None:
    """--trace: show what one graph node did."""
    if node == "route":
        print(f"  route      → {update['route']}")
    elif node == "transform":
        print(f"  transform  → {len(update['queries'])} search queries")
        for q in update["queries"]:
            print(f"               · {q[:100]}")
    elif node == "retrieve":
        print(f"  retrieve   → {len(update['documents'])} candidates (best 5 shown)")
        for doc in update["documents"][:5]:
            fusion = doc.metadata.get("fusion_score")
            print(f"               · {source_label(doc.metadata)}"
                  + (f"  (RRF {fusion})" if fusion is not None else ""))
    elif node == "rerank":
        print(f"  rerank     → kept {len(update['documents'])}")
        for doc in update["documents"]:
            score = doc.metadata.get("rerank_score")
            print(f"               · {source_label(doc.metadata)}"
                  + (f"  (relevance {score:g})" if score is not None else ""))
    elif node == "generate":
        citations = update.get("citations", [])
        verified = sum(c["verified"] is True for c in citations)
        print(f"  generate   → answerable: {update.get('answerable')}, "
              f"{len(citations)} citations ({verified} quotes verified)")


def cmd_ask(question: str, graph=None, history=None, filters=None, trace=False) -> str:
    """Send one message through the graph, print the reply, and return it."""
    graph = graph or create_graph(get_settings())
    state = {"question": question, "history": history or []}
    if filters:
        state["filters"] = filters  # search only chunks with this metadata
    if trace:
        print("\n🔍 Trace")
    shown = ""  # the part of the reply already printed
    for event in stream_graph(graph, state):  # steps and tokens, as they happen
        if event.kind == "step" and trace and event.node != "generate":
            print_step(event.node, event.data)
        elif event.kind == "text" and event.data.startswith(shown):
            print(("\n🤖 " if not shown else "") + event.data[len(shown):], end="", flush=True)
            shown = event.data
        elif event.kind == "done":
            result = event.data
    if not shown:  # nothing streamed (e.g. "I don't know" without an LLM call)
        print(f"\n🤖 {result['answer']}", end="")
    print()
    if trace and result.get("route") == "documents":
        print_step("generate", result)
    if result.get("citations"):
        print(f"\n📌 Cited:\n{format_citations(result['citations'])}")
    if result.get("documents"):  # chat and general answers have no sources
        title = "Sources" if result.get("answerable", True) else "Searched (no answer found)"
        print(f"\n📚 {title}:\n{format_sources(result['documents'])}")
    return result["answer"]


def print_memory(memory: ConversationMemory, session: Session, history) -> None:
    """--trace: what the LLM will see of the conversation (Section 8)."""
    words = [m for m in history if m.type != "system"]
    print(f"  memory     → {len(session.messages)} messages stored · "
          f"summary covers {session.summarized} · window: {len(words)} messages, "
          f"~{count_tokens(history)}/{memory.max_tokens} tokens")


def cmd_chat(filters=None, settings=None, trace=False, session_id=None) -> None:
    settings = settings or get_settings()
    graph = create_graph(settings)  # build once, reuse for every message
    # Section 8: the conversation is kept in SESSION_STORE, not in a Python list, so it
    # survives quitting and can be resumed (and read by the API: the same store).
    memory = ConversationMemory.from_settings(settings, get_llm(settings))
    try:
        session = memory.load(session_id) if session_id else memory.start()
    except SessionNotFound:
        sys.exit(f"❌ No saved conversation {session_id}. See: uv run python -m app.cli sessions")
    print("DocuMind is ready. Chat, or ask about your documents (type 'exit' to quit).")
    print(f"💾 Conversation {session.id} · {settings.session_store}"
          + (f" · resuming {len(session.messages)} messages" if session.messages else ""))
    if filters:
        print(f"Searching only: {filters}")
    while (question := input("\n🧑 You: ").strip()).lower() not in {"exit", "quit"}:
        if question:
            session = memory.load(session.id)
            history = memory.history(session)  # summary + latest messages, in budget
            if trace:
                print("\n🧠 Memory")
                print_memory(memory, session, history)
            answer = cmd_ask(question, graph, history, filters, trace)
            memory.remember(session.id, question, answer)
            if memory.compact(session.id) and trace:  # long? fold the oldest into a summary
                print("\n🧠 Summarized the older messages (the next prompt gets the summary)")
    print(f"\nResume later: uv run python -m app.cli chat --session {session.id}")


def cmd_sessions(session_id: str | None) -> None:
    """List saved conversations, or show one: its summary and its window."""
    settings = get_settings()
    memory = ConversationMemory.from_settings(settings, llm=None)  # reading: no LLM needed
    if session_id is None:
        sessions = memory.store.list()
        print(f"{len(sessions)} conversation(s) in {settings.session_store}, newest first:")
        for s in sessions:
            print(f"  {s.id}  {s.updated_at[:16].replace('T', ' ')}  {s.title or '(empty)'}")
        return
    try:
        session = memory.load(session_id)
    except SessionNotFound:
        sys.exit(f"❌ No saved conversation {session_id}")
    history = memory.history(session)
    print(f"── {session.title or '(empty)'} · {len(session.messages)} messages")
    print_memory(memory, session, history)
    if session.summary:
        print(f"\n[summary of the first {session.summarized} messages]\n{session.summary}")
    print("\n[window: sent word for word]")
    for m in history:
        if m.type != "system":
            print(f"  {'🧑' if m.type == 'human' else '🤖'} {m.content[:200]}")


def cmd_stats() -> None:
    settings = get_settings()
    metadatas = stored_metadatas(get_vector_store(settings, get_embeddings(settings)))
    print(f"{settings.vector_store} · collection '{settings.collection_name}' · "
          f"{len(metadatas)} chunks")
    for source in sorted({m.get("source", "unknown") for m in metadatas}):
        count = sum(m.get("source", "unknown") == source for m in metadatas)
        print(f"  {count:4}  {source}")


def cmd_reset() -> None:
    settings = get_settings()
    clear_vector_store(get_vector_store(settings, get_embeddings(settings)))
    print(f"🗑️  {settings.vector_store} collection '{settings.collection_name}' emptied")


def cmd_prompts(name: str | None, version: str) -> None:
    """List every prompt file, or print one: no API key needed."""
    if name is None:
        names = sorted({p.name.split(".")[0] for p in PROMPT_DIR.glob("*.yaml")})
        print(f"Prompts in {PROMPT_DIR}:")
        for n in names:
            print(f"  {n:12} {', '.join(versions(n)):10} {load_prompt(n).description}")
        print("\nShow one:  uv run python -m app.cli prompts rag_answer --version v1")
        return
    prompt = load_prompt(name, version)
    print(f"── {prompt.path.name} · {prompt.description}\n")
    print(f"Changes:\n{prompt.changes}\n")
    print(f"[system]\n{prompt.system}\n")
    if prompt.history:
        print("[history]  … the conversation so far …\n")
    print(f"[human]\n{prompt.human}")


def cmd_serve(host: str, port: int, reload: bool) -> None:
    """Start the FastAPI app with uvicorn, the web server that runs it."""
    import logging

    import uvicorn

    from app.api.services import MISSING_KEY

    if get_settings().openai_api_key is None:
        sys.exit(f"❌ {MISSING_KEY}")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
    print(f"📡 DocuMind API on http://{host}:{port}  ·  try it: http://{host}:{port}/docs")
    # "app.api.main:app" as text, not the object: --reload needs to re-import it
    uvicorn.run("app.api.main:app", host=host, port=port, reload=reload)


def filters_from(args) -> dict:
    """--source / --file-type flags → the neutral filter dict used by the graph."""
    filters = {}
    if args.source:
        filters["source"] = args.source
    if args.file_type:
        filters["file_type"] = args.file_type
    return filters


def add_filter_flags(parser) -> None:
    parser.add_argument("--source", nargs="+", help="search only these files")
    parser.add_argument("--file-type", nargs="+", help="search only these types, e.g. pdf docx")


def add_retrieval_flags(parser) -> None:
    """Section 4: override the retrieval settings from .env for one run."""
    parser.add_argument("--mode", choices=["vector", "hybrid"], help="RETRIEVAL_MODE")
    parser.add_argument("--reranker", choices=["none", "llm", "cross-encoder"], help="RERANKER")
    parser.add_argument("--transform", help="QUERY_TRANSFORM",
                        choices=["none", "rewrite", "multi-query", "hyde", "decompose"])
    parser.add_argument("--parents", action="store_true", help="PARENT_CONTEXT=true")
    parser.add_argument("--prompt", help="RAG_PROMPT_VERSION, e.g. v1")
    parser.add_argument("--trace", action="store_true", help="print what each step did")


def settings_from(args):
    """The settings from .env, with any --mode / --reranker / --transform / --parents /
    --prompt applied."""
    overrides = {key: value for key, value in [
        ("retrieval_mode", args.mode), ("reranker", args.reranker),
        ("query_transform", args.transform), ("parent_context", args.parents or None),
        ("rag_prompt_version", args.prompt),
    ] if value is not None}
    return get_settings().model_copy(update=overrides)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # print emojis safely on Windows consoles
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="documind", description="Chat with your documents.")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="load documents into the vector store")
    ingest_parser.add_argument("path", nargs="?", default=str(ROOT / "data" / "sample"))
    inspect_parser = commands.add_parser("inspect", help="show the chunks, without storing")
    inspect_parser.add_argument("path", nargs="?", default=str(ROOT / "data" / "sample"))
    inspect_parser.add_argument("-n", "--limit", type=int, default=5, help="chunks to print")
    ask_parser = commands.add_parser("ask", help="ask one question")
    ask_parser.add_argument("question")
    add_filter_flags(ask_parser)
    add_retrieval_flags(ask_parser)
    chat_parser = commands.add_parser("chat", help="interactive chat")
    add_filter_flags(chat_parser)
    add_retrieval_flags(chat_parser)
    chat_parser.add_argument("--session", help="resume a saved conversation (see: sessions)")
    sessions_parser = commands.add_parser("sessions", help="saved conversations (Section 8)")
    sessions_parser.add_argument("id", nargs="?", help="show one: its summary and window")
    commands.add_parser("stats", help="what's in the vector store")
    commands.add_parser("reset", help="delete everything in the vector store")
    prompts_parser = commands.add_parser("prompts", help="list the prompt files, or show one")
    prompts_parser.add_argument("name", nargs="?", help="e.g. rag_answer")
    prompts_parser.add_argument("--version", default="latest", help="e.g. v1 (default: latest)")
    serve_parser = commands.add_parser("serve", help="start the HTTP API (FastAPI)")
    serve_parser.add_argument("--host", default="127.0.0.1",
                              help="127.0.0.1 = this computer only; 0.0.0.0 = your network too")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true", help="restart on code changes")

    args = parser.parse_args()
    if args.command == "ingest":
        cmd_ingest(args.path)
    elif args.command == "inspect":
        cmd_inspect(args.path, args.limit)
    elif args.command == "ask":
        graph = create_graph(settings_from(args))
        cmd_ask(args.question, graph, filters=filters_from(args), trace=args.trace)
    elif args.command == "chat":
        cmd_chat(filters_from(args), settings_from(args), args.trace, args.session)
    elif args.command == "sessions":
        cmd_sessions(args.id)
    elif args.command == "stats":
        cmd_stats()
    elif args.command == "reset":
        cmd_reset()
    elif args.command == "prompts":
        cmd_prompts(args.name, args.version)
    elif args.command == "serve":
        cmd_serve(args.host, args.port, args.reload)


if __name__ == "__main__":
    main()
