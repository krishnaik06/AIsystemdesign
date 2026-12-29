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
    uv run python -m app.cli db [SQL]         the company database (Section 9)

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

    Section 9: agentic RAG. --trace shows the route, the grades, retries and tool calls:
    uv run python -m app.cli ask "How many people work in Berlin?" --trace     # database
    uv run python -m app.cli ask "What's the weather in Berlin today?" --trace # web
    uv run python -m app.cli ask "Can I bring my dog to work?" --trace         # grade, retry
    uv run python -m app.cli ask "Who heads IT, and what's the laptop policy?" --agent --trace
    uv run python -m app.cli db                      # the company database: its tables
    uv run python -m app.cli db "SELECT * FROM offices"

    Section 10: tables and images in PDFs, and more data in the database:
    uv run python -m app.cli inspect --content-type table      # the tables found in PDFs
    uv run python -m app.cli ask "Which office's engagement score fell?" --trace  # a chart
    uv run python -m app.cli ask "Revenue in Europe in Q3?" --content-type table   # tables only
    uv run python -m app.cli ask "How much did Sales spend on travel?" --trace    # CSV → SQL

    Section 11: users and tenants (AUTH=on in .env). Each user sees only their tenant's
    documents, in their groups:
    uv run python -m app.cli users demo              # alice, bob (northwind), carol (bramblewood)
    uv run python -m app.cli ingest data/tenants/northwind_hr --tenant northwind --group hr
    uv run python -m app.cli ingest data/tenants/bramblewood --tenant bramblewood
    uv run python -m app.cli stats                   # chunks per tenant and group
    uv run python -m app.cli ask "What are the salary bands?" --as northwind:alice  # hr
    uv run python -m app.cli ask "What are the salary bands?" --as northwind:bob    # not hr
    uv run python -m app.cli ask "How many days of annual leave?" --as bramblewood:carol

    Section 15: every answer prints its time, tokens and cost; --trace shows each step's.
    uv run python -m app.cli ask "How many days of annual leave?" --trace --cache exact
    uv run python -m app.cli ask "How many days of annual leave?" --cache exact   # a hit
    uv run python -m app.cli ask "Compare the leave and the sick-leave rules" --routing
    uv run python -m app.cli usage                   # tokens and cost per user (the ledger)

    Section 17: ingest is incremental. Unchanged files are skipped, changed ones updated:
    uv run python -m app.cli ingest                  # again: every file "unchanged", 0 calls
    uv run python -m app.cli delete travel_policy.md # its chunks, and its index record
    uv run python -m app.cli reindex                 # after CHUNK_SIZE=...: the stale files
    uv run python -m app.workers                     # a worker (INGEST_QUEUE=redis)
"""

import argparse
import sqlite3
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.auth import User, UserStore, allowed_routes, issue_token, scoped
from app.cache import AnswerCache
from app.config import ROOT, get_settings
from app.generation.prompts import PROMPT_DIR, load_prompt, versions
from app.generation.streaming import stream_graph
from app.graph.builder import create_graph
from app.guardrails import OutputGuard
from app.ingestion.index import DocumentIndex, delete_file, files_in, index_file
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import chunk_path
from app.memory import ConversationMemory, Session, SessionNotFound
from app.memory.context import count_tokens
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import clear_vector_store, get_vector_store, stored_metadatas
from app.tools.database import SqlDatabase, UnsafeQuery
from app.usage import Usage, UsageLedger, UsageTracker, price_table

CONTENT_TYPES = ["text", "table", "image"]  # Section 10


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


def cmd_ingest(path: str, tenant: str | None = None, group: str = "everyone",
               force: bool = False) -> None:
    settings = get_settings()
    vector_store = get_vector_store(settings, get_embeddings(settings))
    if settings.image_descriptions == "llm":
        print("🖼️  Describing images with a vision model: one call per image (Section 10)")
    tenant = tenant or settings.default_tenant
    index = DocumentIndex.from_settings(settings)  # Section 17: what is stored, per file
    results = [index_file(file, vector_store, settings, index, tenant=tenant, group=group,
                          force=force) for file in files_in(path)]
    for r in results:
        print(f"  {r.action:9} {r.source:40} {r.chunks:4} chunks"
              + (f"  (+{r.added} −{r.removed})" if r.action == "updated" else ""))
    if any(r.action != "unchanged" for r in results):
        forget_cached_answers(settings)
    changed = Counter(r.action for r in results)
    print(f"✅ {len(results)} files for {tenant} · group {group}: "
          + ", ".join(f"{n} {action}" for action, n in sorted(changed.items()))
          + f" · {sum(r.added for r in results)} chunks embedded"
          f", {sum(r.removed for r in results)} removed"
          f" (strategy: {settings.chunk_strategy}"
          f", context: {settings.contextual_chunks}, PDFs: {settings.pdf_parser}"
          f", images: {settings.image_descriptions})")


def cmd_delete(source: str, tenant: str | None = None) -> None:
    """Section 17: remove one document's chunks (and its index record)."""
    settings = get_settings()
    tenant = tenant or settings.default_tenant
    vector_store = get_vector_store(settings, get_embeddings(settings))
    count = delete_file(source, vector_store, DocumentIndex.from_settings(settings), tenant)
    forget_cached_answers(settings)
    print(f"🗑️  {source} ({tenant}): " + (f"{count} chunks deleted" if count
                                          else "deleted by filter (it wasn't in the index)"))


def cmd_reindex(everything: bool = False, tenant: str | None = None) -> None:
    """Section 17: re-ingest the files chunked with other settings (or every file)."""
    settings = get_settings()
    index = DocumentIndex.from_settings(settings)
    records = index.records(tenant) if everything else index.stale(settings, tenant)
    if not records:
        print("✅ Nothing to re-index: every file was chunked with today's settings")
        return
    vector_store = get_vector_store(settings, get_embeddings(settings))
    for record in records:
        if not Path(record.path).exists():
            print(f"  ⚠️  {record.source}: {record.path} is gone: delete it, or ingest it again")
            continue
        r = index_file(record.path, vector_store, settings, index, tenant=record.tenant,
                       group=record.group, force=True)
        print(f"  re-indexed {record.tenant}/{r.source}: {r.chunks} chunks"
              f" (+{r.added} −{r.removed})")
    forget_cached_answers(settings)


def cmd_inspect(path: str, limit: int = 5, content_type: str | None = None) -> None:
    """Show how files are chunked, WITHOUT embedding anything (free, no API key).

    Images are not described here (that costs a call each): see them after `ingest`."""
    settings = get_settings()
    chunks = chunk_path(path, settings)
    kinds = Counter(c.metadata.get("content_type", "text") for c in chunks)
    if content_type:  # Section 10: e.g. only the tables
        chunks = [c for c in chunks if c.metadata.get("content_type", "text") == content_type]
    print(f"{sum(kinds.values())} chunks ({', '.join(f'{n} {k}' for k, n in kinds.items())})"
          f" · strategy {settings.chunk_strategy} · size {settings.chunk_size}"
          f" · overlap {settings.chunk_overlap} · PDFs: {settings.pdf_parser}\n")
    for chunk in chunks[:limit]:
        print(f"── {source_label(chunk.metadata)}  ({len(chunk.page_content)} chars)")
        print(chunk.page_content[:300].strip(), "\n")


def print_step(node: str, update: dict) -> None:
    """--trace: show what one graph node did."""
    if node == "route":  # the reason too, e.g. "(database is not allowed for this user)"
        reason = (update.get("actions") or [""])[0].partition("(")[2].rstrip(")")
        print(f"  route      → {update['route']}" + (f"  ({reason})" if reason else ""))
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
    elif node in ("grade", "retry", "web_search", "database", "agent", "tools"):
        for action in update.get("actions", []):  # Section 9: one line per action
            action = action.removeprefix(f"{node} → ")  # "grade → 1 of 4" → "1 of 4"
            print(f"  {node:10} → {action}")
    elif node in ("cache_lookup", "cache_store"):  # Section 15
        for action in update.get("actions", []):
            print(f"  {'cache':10} → {action.removeprefix('cache → ')}")
    elif node in ("guard_input", "guard_output"):  # Section 14
        actions = update.get("actions") or (
            [f"guard → allowed ({update['guard']['by']})"] if update.get("guard") else [])
        for action in actions:
            print(f"  {'guard':10} → {action.removeprefix('guard → ')}")
    elif node == "generate":
        citations = update.get("citations", [])
        verified = sum(c["verified"] is True for c in citations)
        for action in update.get("actions", []):  # Section 15: budget, model routing
            if action.startswith(("budget →", "model →")):  # (the final state has them all)
                print(f"  {'generate':10} → {action}")
        print(f"  generate   → answerable: {update.get('answerable')}, "
              f"{len(citations)} citations ({verified} quotes verified)")


def cmd_ask(question: str, graph=None, history=None, filters=None, trace=False,
            routes=None, preview=None, *, user_id: str = "", settings=None) -> str:
    """Send one message through the graph, print the reply, and return it."""
    settings = settings or get_settings()
    graph = graph or create_graph(settings)
    tracker = UsageTracker()  # Section 15: where the time and the money went
    state = {"question": question, "history": history or []}
    if filters:
        state["filters"] = filters  # search only chunks with this metadata
    if routes is not None:
        state["routes"] = routes  # Section 11: --as a user of another tenant: no database
    if trace:
        print("\n🔍 Trace")
    shown = ""  # the part of the reply already printed
    for event in stream_graph(graph, state, preview,  # steps and tokens, as they happen
                              {"callbacks": [tracker]}):
        if event.kind == "step" and trace and event.node != "generate":
            print_step(event.node, event.data)
        elif event.kind == "text" and event.data.startswith(shown):
            print(("\n🤖 " if not shown else "") + event.data[len(shown):], end="", flush=True)
            shown = event.data
        elif event.kind == "done":
            result = event.data
    if not shown:  # nothing streamed (e.g. "I don't know" without an LLM call)
        print(f"\n🤖 {result['answer']}", end="")
    elif result["answer"] != shown:  # Section 14: the output guard changed the answer
        print(f"\n\n🛡️  The final answer:\n{result['answer']}", end="")
    print()
    for warning in result.get("warnings") or []:  # Section 14
        print(f"⚠️  {warning}")
    if trace and result.get("documents"):
        print_step("generate", result)
    if result.get("sql"):  # Section 9: the query the database route ran
        print(f"\n🗄️  SQL: {result['sql']}")
    if result.get("citations"):
        print(f"\n📌 Cited:\n{format_citations(result['citations'])}")
    if result.get("documents"):  # chat and general answers have no sources
        title = "Sources" if result.get("answerable", True) else "Searched (no answer found)"
        print(f"\n📚 {title}:\n{format_sources(result['documents'])}")
    print_usage(tracker.summary(price_table(settings.model_prices)), result, trace,
                user_id, settings)
    return result["answer"]


def print_usage(usage: Usage, result: dict, trace: bool, user_id: str, settings) -> None:
    """Section 15: one line per answer; --trace adds each step's time. Written to the
    ledger (`usage` shows it)."""
    hit = (result.get("cache") or {}).get("hit")
    print(f"\n{usage.line()}" + (f" · cache hit ({hit})" if hit else "")
          + (f" · {result['model']}" if result.get("model") else ""))
    if trace and usage.steps:
        total = sum(usage.node_ms().values()) or 1
        for node, ms in sorted(usage.node_ms().items(), key=lambda kv: -kv[1]):
            print(f"   {node:13} {ms:8.0f} ms  {'█' * max(1, round(20 * ms / total))}")
    UsageLedger.from_settings(settings).record(
        usage, user_id=user_id, tenant=user_id.partition(":")[0] if user_id else "",
        route=result.get("route", ""), cache=hit or "")


def print_memory(memory: ConversationMemory, session: Session, history) -> None:
    """--trace: what the LLM will see of the conversation (Section 8)."""
    words = [m for m in history if m.type != "system"]
    print(f"  memory     → {len(session.messages)} messages stored · "
          f"summary covers {session.summarized} · window: {len(words)} messages, "
          f"~{count_tokens(history)}/{memory.max_tokens} tokens")


def cmd_chat(filters=None, settings=None, trace=False, session_id=None,
             user: User | None = None) -> None:
    settings = settings or get_settings()
    graph = create_graph(settings)  # build once, reuse for every message
    preview = OutputGuard.from_settings(settings).preview if settings.output_guard else None
    # Section 8: the conversation is kept in SESSION_STORE, not in a Python list, so it
    # survives quitting and can be resumed (and read by the API: the same store).
    memory = ConversationMemory.from_settings(settings, get_llm(settings))
    try:
        session = memory.load(session_id) if session_id else memory.start(
            owner=user.id if user else "")
        if user is not None and session.owner != user.id:
            raise SessionNotFound(session_id)  # Section 11: only your own conversations
    except SessionNotFound:
        sys.exit(f"❌ No saved conversation {session_id}. See: uv run python -m app.cli sessions")
    print("DocuMind is ready. Chat, or ask about your documents (type 'exit' to quit).")
    print(f"💾 Conversation {session.id} · {settings.session_store}"
          + (f" · resuming {len(session.messages)} messages" if session.messages else ""))
    if filters:
        print(f"Searching only: {filters}")
    routes = allowed_routes(user, settings.default_tenant)
    while (question := input("\n🧑 You: ").strip()).lower() not in {"exit", "quit"}:
        if question:
            session = memory.load(session.id)
            history = memory.history(session)  # summary + latest messages, in budget
            if trace:
                print("\n🧠 Memory")
                print_memory(memory, session, history)
            answer = cmd_ask(question, graph, history, filters, trace, routes, preview,
                             user_id=user.id if user else "", settings=settings)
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


def cmd_db(sql: str | None, rebuild: bool) -> None:
    """Section 9: the company database the "database" route queries. No API key needed."""
    settings = get_settings()
    database = SqlDatabase.from_settings(settings)
    if database is None:
        sys.exit("❌ SQL_DATABASE is empty in .env: there is no database route.")
    database.ensure(rebuild)
    if rebuild:
        print(f"🔁 Rebuilt {database.path} from data/database/ (northwind.sql + CSV files)")
    if sql is None:
        print(f"── {database.path} (read-only for the chatbot)\n")
        print(database.schema())
        print('\nTry: uv run python -m app.cli db "SELECT city, desks FROM offices"')
        return
    try:
        print(database.run(sql).as_table())
    except (UnsafeQuery, sqlite3.Error) as error:  # the same walls the chatbot hits
        sys.exit(f"❌ {error}")


def cmd_stats() -> None:
    settings = get_settings()
    metadatas = stored_metadatas(get_vector_store(settings, get_embeddings(settings)))
    print(f"{settings.vector_store} · collection '{settings.collection_name}' · "
          f"{len(metadatas)} chunks")
    # Section 11: per tenant and group. "-" = stored before Section 11: re-ingest it
    counts = Counter((m.get("tenant", "-"), m.get("group", "-"), m.get("source", "unknown"))
                     for m in metadatas)
    for (tenant, group, source), count in sorted(counts.items()):
        print(f"  {count:4}  {tenant:12} {group:10} {source}")


def forget_cached_answers(settings) -> None:
    """Section 15: the documents changed: a cached answer may be wrong now."""
    if settings.cache != "off":
        forgotten = AnswerCache(settings.cache_db).clear()
        if forgotten:
            print(f"🧹 Forgot {forgotten} cached answers (the documents changed)")


def cmd_usage(days: int = 30) -> None:
    """Section 15: what each user spent, from the ledger (USAGE_DB)."""
    settings = get_settings()
    ledger = UsageLedger.from_settings(settings)
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
    print(f"Usage since {since} (UTC) · ledger {settings.usage_db}\n")
    print(f"  {'user':24} {'requests':>8} {'cached':>7} {'tokens':>10} {'cost':>10} "
          f"{'avg time':>9}")
    for user_id, t in ledger.by_user(since).items():
        print(f"  {user_id or 'local':24} {t.requests:8} {t.cached:7} "
              f"{t.input_tokens + t.output_tokens:10,} ${t.cost_usd:9.4f} "
              f"{t.avg_latency_ms / 1000:8.2f}s")
    total = ledger.totals(None, since)
    print(f"\n  {'all':24} {total.requests:8} {total.cached:7} "
          f"{total.input_tokens + total.output_tokens:10,} ${total.cost_usd:9.4f}")
    if settings.user_daily_budget_usd:
        print(f"\nDaily budget: ${settings.user_daily_budget_usd:.2f} per user (API: 429 past it)")


def cmd_feedback(days: int = 30, down_only: bool = False) -> None:
    """Section 16: the 👍/👎 users gave, newest last (FEEDBACK_DB)."""
    from app.observability import FeedbackStore

    settings = get_settings()
    store = FeedbackStore.from_settings(settings)
    since = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
    counts = store.counts()
    print(f"Feedback since {since[:10]} · {settings.feedback_db} · {counts['answers']} answers "
          f"kept · {counts['up']} 👍 · {counts['down']} 👎\n")
    for a in store.graded(0 if down_only else None, since):
        print(f"{'👍' if a.score else '👎'} {a.at[:16]}  {a.request_id}  {a.user_id or 'local'}"
              f"  {a.route} · {a.model or '-'}")
        print(f"   Q: {a.question[:100]}")
        print(f"   A: {a.answer[:100].replace(chr(10), ' ')}")
        if a.comment:
            print(f"   💬 {a.comment[:100]}")
    print("\nTurn the 👎 into test cases:  uv run python -m evals.feedback")


def cmd_reset() -> None:
    settings = get_settings()
    clear_vector_store(get_vector_store(settings, get_embeddings(settings)))
    index = DocumentIndex.from_settings(settings)  # Section 17: nothing is stored now
    for tenant in {r.tenant for r in index.records()}:
        index.remove(tenant)
    forget_cached_answers(settings)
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
    import uvicorn

    from app.api.services import MISSING_KEY
    from app.observability import setup_logging

    settings = get_settings()
    if (
        settings.openrouter_api_key is None
        or not settings.openrouter_api_key.get_secret_value().strip()
    ):
        sys.exit(f"❌ {MISSING_KEY}")
    setup_logging(settings)  # Section 16: LOG_FORMAT=text or json
    print(f"📡 DocuMind API on http://{host}:{port}  ·  try it: http://{host}:{port}/docs")
    # "app.api.main:app" as text, not the object: --reload needs to re-import it
    # log_config=None: uvicorn's own lines go through our handler too (JSON when asked)
    uvicorn.run("app.api.main:app", host=host, port=port, reload=reload, log_config=None)


def cmd_users(args) -> None:
    """Section 11: users, their API keys and tokens. No OpenAI key needed."""
    import secrets

    settings = get_settings()
    if args.action == "secret":  # for JWT_SECRET in .env
        print(secrets.token_urlsafe(48))
        return
    store = UserStore.from_settings(settings)
    if args.action == "list":
        for u in store.list(args.tenant):
            print(f"  {u.id:24} {u.role:7} groups: {', '.join(u.can_read())}")
        return
    if args.action == "demo":  # the course's example users
        people = [("northwind", "alice", "admin", ["hr"]), ("northwind", "bob", "member", []),
                  ("bramblewood", "carol", "admin", [])]
        for tenant, name, role, groups in people:
            user = store.add(tenant, name, role, groups)
            print(f"  {user.id:18} {role:7} {', '.join(user.can_read()):16} "
                  f"key: {store.new_key(user.id)}")
        print("\nKeys are shown ONCE (only their hashes are stored). Keep them somewhere safe.")
        return
    if not args.user:
        sys.exit("❌ Name the user, e.g. northwind:alice (add: --tenant northwind alice)")
    if args.action == "add":
        tenant = args.tenant or settings.default_tenant
        user = store.add(tenant, args.user.split(":")[-1], args.role, args.groups or [])
        print(f"✅ {user.id} · {user.role} · groups: {', '.join(user.can_read())}")
        print(f"🔑 API key (shown once): {store.new_key(user.id)}")
        return
    user = store.get(args.user)
    if user is None:
        sys.exit(f"❌ No user {args.user}. See: uv run python -m app.cli users list")
    if args.action == "key":
        print(f"🔑 New API key for {user.id} (shown once): {store.new_key(user.id)}")
    elif args.action == "revoke":
        print(f"🗑️  Revoked {store.revoke_keys(user.id)} key(s) of {user.id}")
    elif args.action == "remove":
        store.remove(user.id)
        print(f"🗑️  Removed {user.id} and their keys")
    elif args.action == "token":
        if settings.jwt_secret is None:
            sys.exit("❌ Set JWT_SECRET in .env first: uv run python -m app.cli users secret")
        token, seconds = issue_token(user, settings.jwt_secret.get_secret_value(),
                                     settings.jwt_minutes)
        print(f"{token}\n\nValid {seconds // 60} minutes. "
              "curl ... -H \"Authorization: Bearer <token>\"")


def acting_user(args, settings) -> User | None:
    """--as USER: ask as that user, with their scope. AUTH=on requires it."""
    if not getattr(args, "as_user", None):
        if settings.auth == "on":
            sys.exit("❌ AUTH=on: every search needs a user's scope. Add --as northwind:alice "
                     "(see: uv run python -m app.cli users list)")
        return None
    user = UserStore.from_settings(settings).get(args.as_user)
    if user is None:
        sys.exit(f"❌ No user {args.as_user}. See: uv run python -m app.cli users list")
    print(f"👤 As {user.id} · {user.role} · reads: {', '.join(user.can_read())}")
    return user


def filters_from(args) -> dict:
    """--source / --file-type / --content-type flags → the neutral filter dict of the graph."""
    filters = {}
    if args.source:
        filters["source"] = args.source
    if args.file_type:
        filters["file_type"] = args.file_type
    if args.content_type:  # Section 10
        filters["content_type"] = args.content_type
    return filters


def add_filter_flags(parser) -> None:
    parser.add_argument("--source", nargs="+", help="search only these files")
    parser.add_argument("--file-type", nargs="+", help="search only these types, e.g. pdf docx")
    parser.add_argument("--content-type", nargs="+", choices=CONTENT_TYPES,
                        help="search only text, tables or image descriptions (Section 10)")
    parser.add_argument("--as", dest="as_user", metavar="USER",
                        help="ask as this user, e.g. northwind:bob: only what they may read "
                             "(Section 11)")


def add_retrieval_flags(parser) -> None:
    """Section 4: override the retrieval settings from .env for one run."""
    parser.add_argument("--mode", choices=["vector", "hybrid"], help="RETRIEVAL_MODE")
    parser.add_argument("--reranker", choices=["none", "llm", "cross-encoder"], help="RERANKER")
    parser.add_argument("--transform", help="QUERY_TRANSFORM",
                        choices=["none", "rewrite", "multi-query", "hyde", "decompose"])
    parser.add_argument("--parents", action="store_true", help="PARENT_CONTEXT=true")
    parser.add_argument("--prompt", help="RAG_PROMPT_VERSION, e.g. v1")
    parser.add_argument("--trace", action="store_true", help="print what each step did")
    # Section 9
    parser.add_argument("--agent", action="store_true", help="ORCHESTRATION=agent (ReAct)")
    parser.add_argument("--no-grade", action="store_true", help="GRADE_DOCUMENTS=false")
    # Section 15
    parser.add_argument("--cache", choices=["off", "exact", "semantic"], help="CACHE")
    parser.add_argument("--routing", action="store_true", help="MODEL_ROUTING=rules")
    parser.add_argument("--budget", type=int, metavar="TOKENS", help="CONTEXT_TOKEN_BUDGET")


def settings_from(args):
    """The settings from .env, with any --mode / --reranker / --transform / --parents /
    --prompt applied."""
    overrides = {key: value for key, value in [
        ("retrieval_mode", args.mode), ("reranker", args.reranker),
        ("query_transform", args.transform), ("parent_context", args.parents or None),
        ("rag_prompt_version", args.prompt),
        ("orchestration", "agent" if args.agent else None),
        ("grade_documents", False if args.no_grade else None),
        ("cache", args.cache), ("model_routing", "rules" if args.routing else None),
        ("context_token_budget", args.budget),
    ] if value is not None}
    return get_settings().model_copy(update=overrides)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # print emojis safely on Windows consoles
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="documind", description="Chat with your documents.")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="load documents into the vector store")
    ingest_parser.add_argument("path", nargs="?", default=str(ROOT / "data" / "sample"))
    ingest_parser.add_argument("--tenant", help="whose documents (default: DEFAULT_TENANT)")
    ingest_parser.add_argument("--group", default="everyone",
                               help="who in the tenant may read them (default: everyone)")
    ingest_parser.add_argument("--force", action="store_true",
                               help="re-chunk and store even unchanged files (Section 17)")
    delete_parser = commands.add_parser("delete", help="delete one document (Section 17)")
    delete_parser.add_argument("source", help="its file name, e.g. travel_policy.md")
    delete_parser.add_argument("--tenant", help="whose (default: DEFAULT_TENANT)")
    reindex_parser = commands.add_parser("reindex",
                                         help="re-ingest files chunked with old settings")
    reindex_parser.add_argument("--all", action="store_true", help="every file, stale or not")
    reindex_parser.add_argument("--tenant", help="only this tenant's files")
    inspect_parser = commands.add_parser("inspect", help="show the chunks, without storing")
    inspect_parser.add_argument("path", nargs="?", default=str(ROOT / "data" / "sample"))
    inspect_parser.add_argument("-n", "--limit", type=int, default=5, help="chunks to print")
    inspect_parser.add_argument("--content-type", choices=CONTENT_TYPES,
                                help="print only these chunks, e.g. table (Section 10)")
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
    db_parser = commands.add_parser("db", help="the company database (Section 9)")
    db_parser.add_argument("sql", nargs="?", help="a SELECT to run (default: show the tables)")
    db_parser.add_argument("--rebuild", action="store_true",
                           help="recreate it from data/database/ (northwind.sql + CSVs)")
    users_parser = commands.add_parser("users", help="users, API keys, tokens (Section 11)")
    users_parser.add_argument("action", choices=["list", "add", "key", "revoke", "remove",
                                                 "token", "demo", "secret"])
    users_parser.add_argument("user", nargs="?", help="e.g. northwind:alice (add: alice)")
    users_parser.add_argument("--tenant", help="add: the tenant · list: only this tenant")
    users_parser.add_argument("--role", choices=["admin", "member"], default="member")
    users_parser.add_argument("--groups", nargs="+", help="add: e.g. hr finance")
    usage_parser = commands.add_parser("usage", help="tokens and cost per user (Section 15)")
    usage_parser.add_argument("--days", type=int, default=30, help="how far back (default 30)")
    feedback_parser = commands.add_parser("feedback", help="users' 👍/👎 (Section 16)")
    feedback_parser.add_argument("--days", type=int, default=30, help="how far back")
    feedback_parser.add_argument("--down", action="store_true", help="only the 👎")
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
        cmd_ingest(args.path, args.tenant, args.group, args.force)
    elif args.command == "delete":
        cmd_delete(args.source, args.tenant)
    elif args.command == "reindex":
        cmd_reindex(args.all, args.tenant)
    elif args.command == "inspect":
        cmd_inspect(args.path, args.limit, args.content_type)
    elif args.command == "ask":
        settings = settings_from(args)
        user = acting_user(args, settings)  # Section 11: --as
        graph = create_graph(settings)
        cmd_ask(args.question, graph, filters=scoped(filters_from(args), user),
                trace=args.trace, routes=allowed_routes(user, settings.default_tenant),
                preview=OutputGuard.from_settings(settings).preview
                if settings.output_guard else None,
                user_id=user.id if user else "", settings=settings)
    elif args.command == "chat":
        settings = settings_from(args)
        user = acting_user(args, settings)
        cmd_chat(scoped(filters_from(args), user), settings, args.trace, args.session, user)
    elif args.command == "users":
        cmd_users(args)
    elif args.command == "sessions":
        cmd_sessions(args.id)
    elif args.command == "db":
        cmd_db(args.sql, args.rebuild)
    elif args.command == "usage":
        cmd_usage(args.days)
    elif args.command == "feedback":
        cmd_feedback(args.days, args.down)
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
