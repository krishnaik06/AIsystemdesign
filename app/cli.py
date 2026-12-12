"""
DocuMind command line.

    uv run python -m app.cli ingest [PATH]    load documents (default: data/sample)
    uv run python -m app.cli inspect [PATH]   show the chunks, without storing them
    uv run python -m app.cli ask "QUESTION"   ask one question
    uv run python -m app.cli chat             interactive chat
    uv run python -m app.cli stats            what's in the vector store
    uv run python -m app.cli reset            delete everything in the vector store

    ask and chat can search only part of the knowledge base:
    uv run python -m app.cli ask "Who manages Berlin?" --source northwind_offices.csv
    uv run python -m app.cli chat --file-type docx html

    Section 4: see each retrieval step, and try other techniques without editing .env:
    uv run python -m app.cli ask "How much PTO do I get?" --trace
    uv run python -m app.cli ask "How much PTO do I get?" --trace --mode vector --reranker none
    uv run python -m app.cli ask "Laptop policy and who to call if stolen?" --transform decompose
"""

import argparse
import sys

from langchain_core.messages import AIMessage, HumanMessage

from app.config import ROOT, get_settings
from app.graph.builder import create_graph
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import chunk_path, ingest
from app.providers.embeddings import get_embeddings
from app.providers.vectorstore import clear_vector_store, get_vector_store, stored_metadatas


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


def cmd_ask(question: str, graph=None, history=None, filters=None, trace=False) -> str:
    """Send one message through the graph, print the reply, and return it."""
    graph = graph or create_graph(get_settings())
    state = {"question": question, "history": history or []}
    if filters:
        state["filters"] = filters  # search only chunks with this metadata
    if trace:  # run node by node, printing each node's output as it happens
        result = dict(state)
        print("\n🔍 Trace")
        for step in graph.stream(state, stream_mode="updates"):
            for node, update in step.items():
                print_step(node, update)
                result.update(update)
    else:
        result = graph.invoke(state)
    print(f"\n🤖 {result['answer']}")
    if result.get("documents"):  # chat and general answers have no sources
        print(f"\n📚 Sources:\n{format_sources(result['documents'])}")
    return result["answer"]


def cmd_chat(filters=None, settings=None, trace=False) -> None:
    graph = create_graph(settings or get_settings())  # build once, reuse for every message
    history = []  # the conversation so far, so the bot remembers context
    print("DocuMind is ready. Chat, or ask about your documents (type 'exit' to quit).")
    if filters:
        print(f"Searching only: {filters}")
    while (question := input("\n🧑 You: ").strip()).lower() not in {"exit", "quit"}:
        if question:
            answer = cmd_ask(question, graph, history, filters, trace)
            history += [HumanMessage(question), AIMessage(answer)]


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
    parser.add_argument("--trace", action="store_true", help="print what each step did")


def settings_from(args):
    """The settings from .env, with any --mode / --reranker / --transform / --parents applied."""
    overrides = {key: value for key, value in [
        ("retrieval_mode", args.mode), ("reranker", args.reranker),
        ("query_transform", args.transform), ("parent_context", args.parents or None),
    ] if value is not None}
    return get_settings().model_copy(update=overrides)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # print emojis safely on Windows consoles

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
    commands.add_parser("stats", help="what's in the vector store")
    commands.add_parser("reset", help="delete everything in the vector store")

    args = parser.parse_args()
    if args.command == "ingest":
        cmd_ingest(args.path)
    elif args.command == "inspect":
        cmd_inspect(args.path, args.limit)
    elif args.command == "ask":
        graph = create_graph(settings_from(args))
        cmd_ask(args.question, graph, filters=filters_from(args), trace=args.trace)
    elif args.command == "chat":
        cmd_chat(filters_from(args), settings_from(args), args.trace)
    elif args.command == "stats":
        cmd_stats()
    elif args.command == "reset":
        cmd_reset()


if __name__ == "__main__":
    main()
