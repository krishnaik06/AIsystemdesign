"""
DocuMind command line.

    uv run python -m app.cli ingest [PATH]    load documents (default: data/sample)
    uv run python -m app.cli inspect [PATH]   show the chunks, without storing them
    uv run python -m app.cli ask "QUESTION"   ask one question
    uv run python -m app.cli chat             interactive chat
    uv run python -m app.cli reset            delete everything in the vector store
"""

import argparse
import sys

from langchain_core.messages import AIMessage, HumanMessage

from app.config import ROOT, get_settings
from app.graph.builder import create_graph
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import chunk_path, ingest
from app.providers.embeddings import get_embeddings
from app.providers.vectorstore import get_vector_store


def format_sources(documents) -> str:
    """One line per retrieved chunk: [1] handbook.md — Leave > Annual leave."""
    return "\n".join(
        f"  [{i}] {source_label(doc.metadata)}" for i, doc in enumerate(documents, start=1)
    )


def cmd_ingest(path: str) -> None:
    settings = get_settings()
    vector_store = get_vector_store(settings, get_embeddings(settings))
    count = ingest(path, vector_store, settings)
    print(f"✅ Stored {count} chunks from {path} (strategy: {settings.chunk_strategy})")


def cmd_inspect(path: str, limit: int = 5) -> None:
    """Show how files are chunked, WITHOUT embedding anything (free, no API key)."""
    settings = get_settings()
    chunks = chunk_path(path, settings)
    print(f"{len(chunks)} chunks · strategy {settings.chunk_strategy} · size {settings.chunk_size}"
          f" · overlap {settings.chunk_overlap}\n")
    for chunk in chunks[:limit]:
        print(f"── {source_label(chunk.metadata)}  ({len(chunk.page_content)} chars)")
        print(chunk.page_content[:300].strip(), "\n")


def cmd_ask(question: str, graph=None, history=None) -> str:
    """Send one message through the graph, print the reply, and return it."""
    graph = graph or create_graph(get_settings())
    result = graph.invoke({"question": question, "history": history or []})
    print(f"\n🤖 {result['answer']}")
    if result.get("documents"):  # chat and general answers have no sources
        print(f"\n📚 Sources:\n{format_sources(result['documents'])}")
    return result["answer"]


def cmd_chat() -> None:
    graph = create_graph(get_settings())  # build once, reuse for every message
    history = []  # the conversation so far, so the bot remembers context
    print("DocuMind is ready. Chat, or ask about your documents (type 'exit' to quit).")
    while (question := input("\n🧑 You: ").strip()).lower() not in {"exit", "quit"}:
        if question:
            answer = cmd_ask(question, graph, history)
            history += [HumanMessage(question), AIMessage(answer)]


def cmd_reset() -> None:
    settings = get_settings()
    get_vector_store(settings, get_embeddings(settings)).reset_collection()
    print("🗑️  Vector store emptied")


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
    commands.add_parser("chat", help="interactive chat")
    commands.add_parser("reset", help="delete everything in the vector store")

    args = parser.parse_args()
    if args.command == "ingest":
        cmd_ingest(args.path)
    elif args.command == "inspect":
        cmd_inspect(args.path, args.limit)
    elif args.command == "ask":
        cmd_ask(args.question)
    elif args.command == "chat":
        cmd_chat()
    elif args.command == "reset":
        cmd_reset()


if __name__ == "__main__":
    main()
