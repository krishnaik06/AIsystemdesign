"""
DocuMind: Enterprise AI Knowledge Assistant (chat UI).

Run, in two terminals:
    uv run python -m app.cli serve               # 1. the API, on port 8000
    uv run streamlit run ui/streamlit_app.py     # 2. this app, on port 8501

Section 7: the UI is a CLIENT of the API. It imports nothing from app/: every answer,
upload and setting comes over HTTP through ui/client.py. It only collects input and
shows output; all the real work happens behind the API.
Section 8: the API keeps each conversation (a session). The app sends only the new
message with its session_id, lists past conversations, and shows what the model
remembers (🧠 Memory).
Section 9: the graph may look in the documents, the company database or the web, grade
what it found and search again. Each answer shows where it came from and what happened
(🧭), and the sidebar switches between the workflow and the agent.
Section 15: each answer shows what it cost (tokens, $) and whether it came from the cache.
Colours come from .streamlit/config.toml; the few extra styles are in CSS below.
"""

import base64
import contextlib
import html
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "ui" importable when Streamlit runs this file

import streamlit as st  # noqa: E402

from ui import client as api  # noqa: E402
from ui.architecture import render as render_architecture  # noqa: E402
from ui.memory_view import render as render_memory  # noqa: E402
from ui.safe_markdown import inert  # noqa: E402

SAMPLE_DIR = ROOT / "data" / "sample"
LOGO = ROOT / "ui" / "assets" / "logo.png"
GOLD = "#0C0B0A"

st.set_page_config(page_title="KoolRAG", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")  # top of the sidebar
LOGO_B64 = base64.b64encode(LOGO.read_bytes()).decode()  # for the logo next to the title

st.markdown(
    f"""
<style>
  .app-header   {{ display: flex; align-items: center; gap: 1rem; }}
  .app-logo     {{ height: 6rem; }}
  [data-testid="stSidebarLogo"] {{ height: 6rem !important; max-height: none !important;
                                  width: auto !important; max-width: 100% !important; }}
  .app-title    {{ color: {GOLD}; font-size: 1.6rem; font-weight: 700; margin: 0; }}
  .app-subtitle {{ color: #B9B6B0; margin: .25rem 0 0 0; }}
  .user-bubble  {{ background: #33343A; border-radius: 10px; padding: .6rem .9rem;
                   display: inline-block; }}
  .meta         {{ color: #9E9B95; font-size: .9rem; margin-top: .4rem; }}
  .kb-file      {{ font-size: .9rem; margin: .15rem 0; }}
  .quote        {{ color: #B9B6B0; font-size: .9rem; margin: 0 0 .35rem 1.6rem; }}
</style>
""",
    unsafe_allow_html=True,
)

USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/smart_toy:"
# What the app does next, once a step has finished (shown while the answer streams).
NEXT_STEP = {"transform": "🔎 Searching the documents…", "retrieve": "⚖️ Ranking the passages…",
             "rerank": "🧪 Checking the passages…", "grade": "✍️ Writing the answer…",
             "retry": "🔎 Searching again…", "web_search": "✍️ Writing the answer…",
             "database": "✍️ Writing the answer…", "agent": "🧰 Using the tools…",
             "tools": "🤔 Reading the results…", "generate": "🛡️ Checking the answer…"}
RETRIEVAL_FIELDS = ("retrieval_mode", "reranker", "query_transform")
# Section 9: where an answer came from
ROUTE_LABEL = {"documents": "📄 the documents", "database": "🗄️ the company database",
               "web": "🌐 the web", "chat": "💬 answered directly", "agent": "🤖 the agent",
               "blocked": "🛡️ nothing: the input guard stopped it"}  # Section 14
ORIGIN_ICON = {"documents": "📄", "database": "🗄️", "web": "🌐"}
CONTENT_ICON = {"table": "📊", "image": "🖼️"}  # Section 10: what kind of passage it is
CONTENT_TYPES = {"text": "Text", "table": "Tables", "image": "Images"}


def next_step(node: str, step: dict) -> str:
    """step = the data of a "step" event: {"node": "route", "route": "chat", "actions": [..]}."""
    if node == "route":
        return {"chat": "💬 Replying…", "database": "🗄️ Querying the company database…",
                "web": "🌐 Searching the web…"}.get(step.get("route"),
                                                     "🔎 Searching the documents…")
    return NEXT_STEP.get(node, "")


def where_from(message: dict) -> str:
    """'🗄️ the company database', or '📄 the documents → 🌐 the web' after a fallback."""
    route = message.get("route")
    if route is None:
        return ""
    origins = {s.get("origin", "documents") for s in message.get("sources") or []}
    label = ROUTE_LABEL[route]
    if route == "documents" and "web" in origins:  # corrective RAG fell back
        label += " → nothing relevant, so 🌐 the web"
    elif route == "agent" and origins:
        label += " · used " + " ".join(ORIGIN_ICON[o] for o in sorted(origins))
    return label


# ---------------------------------------------------------------
# One API client, reused across reruns (Streamlit re-runs this script on every click).
# ---------------------------------------------------------------
@st.cache_resource
def get_client() -> api.DocuMindClient:
    return api.connect()


def open_session(session_id: str | None, messages: list[dict] | None = None) -> None:
    """Show this conversation (None: a new one, created on the first question)."""
    st.session_state.session_id = session_id
    st.session_state.messages = messages or []
    if session_id:
        st.query_params["session"] = session_id  # in the URL: a refresh keeps it
    else:
        st.query_params.pop("session", None)


def load_session(client: api.DocuMindClient, session_id: str) -> None:
    """Open a stored conversation: its messages come from the server."""
    try:
        session = client.session(session_id)
    except api.ApiError as error:
        if error.code != "session_not_found":
            raise
        st.session_state.notice = "That conversation no longer exists: starting a new one."
        open_session(None)
        return
    open_session(session_id, [{"role": m["role"], "content": m["content"]}
                              for m in session["messages"]])


def source_line(source: dict) -> str:
    relevance = source.get("relevance")  # the reranker's score (Section 4)
    score = f" · relevance {relevance:g}" if relevance is not None else ""
    icon = ORIGIN_ICON.get(source.get("origin", "documents"), "")  # Section 9
    icon = CONTENT_ICON.get(source.get("content_type", "text"), icon)  # Section 10
    return f"[{source['number']}] {icon} {source['label']}{score}"


def show_source(source: dict) -> None:
    """One retrieved passage. Section 10: tables as tables, images as the picture itself."""
    st.caption(source_line(source))
    if source.get("suspicious"):  # Section 14: the ingestion scan flagged it
        st.caption(f"⚠️ Flagged ({source['suspicious']}): "
                   "the model was told to treat it as data.")
    if source.get("content_type") == "image" and source.get("image"):
        # The picture may be gone (storage cleared): the description below still shows.
        with contextlib.suppress(api.ApiError):
            st.image(get_client().image(source["image"]), width=420)
    if source.get("content_type") == "table":
        st.markdown(inert(source["text"][:2000]))  # the Markdown table, rendered
    else:  # "# Benefits FAQ" would render as a huge heading: show it as a plain line
        st.caption(re.sub(r"^#+\s*", "", inert(source["text"][:500]), flags=re.MULTILINE))


def show_user(content: str) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        # escape: the user's text is shown as text, never as HTML
        bubble = f'<div class="user-bubble">{html.escape(content)}</div>'
        st.markdown(bubble, unsafe_allow_html=True)


CHECK = {True: "✓ quote found in the passage", False: "⚠️ quote NOT found in the passage",
         None: ""}


def show_citations(citations: list[dict]) -> None:
    """Section 5: each cited passage, its quote, and whether the quote is really in it."""
    for c in citations:
        st.markdown(f"[{c['passage']}] {c['source']} · {CHECK[c['verified']]}")
        if c["quote"]:
            quote = html.escape(c["quote"])  # model output: shown as text, never as HTML
            st.markdown(f'<div class="quote">“{quote}”</div>', unsafe_allow_html=True)


def usage_text(message: dict) -> str:
    """Section 15: ' · ⚡ cached · 1,850 tokens · $0.00041 · gpt-4o' (from ChatResponse)."""
    usage, parts = message.get("usage") or {}, []
    if message.get("cached"):
        parts.append(f"⚡ cached ({message['cached']})")
    if usage:
        tokens = usage["input_tokens"] + usage["output_tokens"]
        parts.append(f"{usage['model_calls']} model calls · {tokens:,} tokens · "
                     f"${usage['cost_usd']:.5f}")
    if message.get("model"):
        parts.append(html.escape(message["model"]))
    return "".join(f" · {p}" for p in parts)


def send_feedback(request_id: str, key: str) -> None:
    """Section 16: 👍 (1) or 👎 (0) clicked → POST /feedback. `client`: this visitor's."""
    score = st.session_state.get(key)
    if score is None:  # clicked again: unselected
        return
    try:
        client.feedback(request_id, "up" if score == 1 else "down")
    except api.ApiError as error:
        st.toast(f"Feedback not saved: {error.message}", icon="⚠️")
    else:
        st.toast("Thanks! Your feedback helps us test DocuMind.", icon="🙏")


def assistant_body(message: dict) -> None:
    """Everything inside an assistant message: answer, timing, citations, passages."""
    if message.get("error"):
        st.error(message["content"])
        return
    sources = message.get("sources")
    if message.get("answerable") is False:
        st.caption("⚠️ Not found in the documents")
    st.markdown(message["content"])
    if message.get("seconds") is not None:
        st.markdown(f'<div class="meta">Response time: {message["seconds"]:.2f} seconds'
                    f'{usage_text(message)}</div>', unsafe_allow_html=True)
    if message.get("queries"):  # the query transform changed what was searched for
        st.caption("🔎 Searched for: " + " · ".join(f"“{q[:120]}”" for q in message["queries"]))
    for warning in message.get("warnings") or []:  # Section 14: the output guard
        st.caption(f"🛡️ {warning}")
    if source := where_from(message):  # Section 9
        st.caption(f"Answered from: {source}")
    if message.get("actions"):  # Section 9: route, searches, grades, retries, tool calls
        with st.expander(f"🧭 How this answer was found · {len(message['actions'])} steps"):
            st.markdown("\n".join(f"{i}. {html.escape(a)}"
                                   for i, a in enumerate(message["actions"], start=1)))
            if message.get("sql"):
                st.code(message["sql"], language="sql")
    if message.get("citations"):
        with st.container(border=True):
            st.markdown("**Cited Sources**")
            show_citations(message["citations"])
    if sources:  # chat and general answers have no sources
        label = (f"All {len(sources)} retrieved passages"
                 if message.get("answerable", True) else "What was searched")
        with st.expander(label):
            for source in sources:
                show_source(source)
    if message.get("request_id"):  # Section 16: grade the answer
        key = f"feedback-{message['request_id']}"
        st.feedback("thumbs", key=key, on_change=send_feedback,
                    args=(message["request_id"], key))


def show_assistant(message: dict) -> None:
    # One container inside the message box, like the streaming message below: the same
    # layout in every run, so Streamlit never shows leftovers of the previous run.
    with st.chat_message("assistant", avatar=BOT_AVATAR), st.container():
        assistant_body(message)


def header(subtitle: str) -> None:
    st.markdown(
        f'<div class="app-header"><img class="app-logo" src="data:image/png;base64,{LOGO_B64}" '
        'alt="KN logo"><div><div class="app-title">Agentic RAG</div>'
        f'<div class="app-subtitle">{html.escape(subtitle)}</div></div></div>',
        unsafe_allow_html=True,
    )
    st.divider()


def cannot_connect(error: api.ApiError) -> None:
    """Explain how to fix the connection, then stop: there's nothing to show without the API."""
    url = api.UiSettings().api_url
    if error.code == "api_unreachable":
        st.error(
            f"**Can't reach the DocuMind API at `{url}`.**\n\n"
            "Since Section 7 this app talks to the API. Start it in a second terminal:\n\n"
            "`uv run python -m app.cli serve`\n\n"
            "then refresh this page. If `serve` stops with a message (for example "
            "OPENROUTER_API_KEY is not set), fix that first. API somewhere else? Set "
            "`DOCUMIND_API_URL` in `.env`."
        )
    elif error.code in ("invalid_token", "not_authenticated") and "auth" in st.session_state:
        # Section 11: the token expired (JWT_MINUTES): sign in again
        sign_out("Your sign-in expired: sign in again.")
    elif error.code == "invalid_api_key":
        st.error(
            "**The API wants an API key.** Put the server's `API_KEY` in `.env` (or set "
            "`DOCUMIND_API_KEY`), then restart: `uv run streamlit run ui/streamlit_app.py`"
        )
    else:
        st.error(f"**The API answered with an error:** {error.message} (`{error.code}`)")
    st.stop()


def sign_in(client: api.DocuMindClient) -> None:
    """Section 11: AUTH=on. Trade the user's API key for a token, kept in THIS browser
    session only (st.session_state), never in the shared, cached client."""
    st.markdown("### Sign in")
    st.caption("This DocuMind server has users and tenants (Section 11). Paste the API key "
               "you were given: `uv run python -m app.cli users demo` makes some.")
    if notice := st.session_state.pop("notice", None):
        st.warning(notice)
    with st.form("sign-in"):
        key = st.text_input("API key", type="password", placeholder="dm_…")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        try:
            st.session_state.auth = client.token(key.strip())  # POST /auth/token
        except api.ApiError as error:
            st.error(error.message)
        else:
            open_session(None)  # a new user starts with a new conversation
            st.rerun()
    st.stop()


def sign_out(notice: str | None = None) -> None:
    for key in ("auth", "messages", "session_id"):
        st.session_state.pop(key, None)
    st.query_params.clear()
    if notice:
        st.session_state.notice = notice
    st.rerun()


def process(client: api.DocuMindClient, files: list[tuple[str, bytes]],
            group: str = "everyone") -> dict:
    """Upload, then poll the job until ingestion finishes (Section 6: 202 + a job id)."""
    with st.status("Uploading…", expanded=False) as status:
        job = client.upload(files, group)
        while job["status"] in ("queued", "running"):
            finished = sum(f["status"] in ("done", "failed") for f in job["files"])
            status.update(label=f"Loading, chunking and embedding… ({job['status']}: "
                                f"{finished}/{len(job['files'])} files)")
            time.sleep(0.5)
            job = client.job(job["id"])
        status.update(label="Done", state="complete" if job["status"] == "done" else "error")
    return job


# ---------------------------------------------------------------
# Connect: everything below comes from the API
# ---------------------------------------------------------------
SUBTITLE = "Section 17 — Scalable ingestion with background workers"
client = get_client()
try:
    auth_on = client.health().get("auth") == "on"  # GET /health: open, no key needed
except api.ApiError as error:
    header(f"DocuMind · {SUBTITLE}")
    cannot_connect(error)
if auth_on:  # Section 11: sign in first, then every call carries this user's token
    if "auth" not in st.session_state:
        header(f"DocuMind · {SUBTITLE}")
        sign_in(client)
    client = client.as_user(st.session_state.auth["access_token"])
me = st.session_state.auth["user"] if auth_on else None  # tenant, role, groups
try:
    info = client.info()  # settings, menus, prompts, the graph (GET /info)
    kb = client.documents()  # what's in the knowledge base (GET /documents)
except api.ApiError as error:
    header(f"DocuMind · {SUBTITLE}")
    cannot_connect(error)

header(f"DocuMind v{info['version']} · {SUBTITLE}")
can_upload = me is None or me["role"] == "admin"  # Section 11: admins add and remove

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "seconds", "sources", ...}]
    st.session_state.session_id = None  # the server's id for this conversation
    if session_id := st.query_params.get("session"):  # the page was refreshed
        load_session(client, session_id)

# ---------------------------------------------------------------
# Sidebar: knowledge base
# ---------------------------------------------------------------
with st.sidebar:
    if me is not None:  # Section 11: who is signed in, and what they may read
        st.markdown(f"**👤 {html.escape(me['name'])}** · {html.escape(me['tenant'])} · "
                    f"{me['role']}")
        st.caption("Reads: " + ", ".join(me["groups"])
                   + ("" if me["database"] else " · no company database"))
        if st.button("Sign out", width="stretch"):
            sign_out()

    # Section 8: conversations live on the server, so they can be listed and reopened
    st.markdown("### Conversations")
    if st.button("➕ New conversation", width="stretch"):
        open_session(None)
        st.rerun()
    for past in client.sessions(limit=8):
        current = past["id"] == st.session_state.session_id
        if st.button(past["title"], key=f"session-{past['id']}", width="stretch",
                     type="primary" if current else "secondary") and not current:
            load_session(client, past["id"])
            st.rerun()
    if st.session_state.session_id and st.button("🗑️ Delete this conversation",
                                                 width="stretch"):
        client.delete_session(st.session_state.session_id)  # DELETE /sessions/{id}
        open_session(None)
        st.rerun()
    if notice := st.session_state.pop("notice", None):
        st.warning(notice)

    st.markdown("### Knowledge Base")
    supported = info["supported_types"]
    uploads, group = None, "everyone"
    if can_upload:
        uploads = st.file_uploader(
            "Upload documents",
            type=[t.lstrip(".") for t in supported],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if me is not None:  # Section 11: who in the tenant may read what is uploaded
            group = st.selectbox("Who may read them", me["groups"],
                                 help="everyone in your tenant, or only one of your groups")
    else:
        st.caption("Only your tenant's admins add documents.")

    if can_upload and st.button("Process Documents", type="primary", width="stretch"):
        if uploads:
            files = [(upload.name, upload.getvalue()) for upload in uploads]
        else:  # nothing uploaded → send the sample documents
            files = [(path.name, path.read_bytes()) for path in sorted(SAMPLE_DIR.iterdir())
                     if path.suffix.lower() in supported]
        try:
            st.session_state.processed = process(client, files, group)
        except api.ApiError as error:  # e.g. 413: over the server's MAX_UPLOAD_MB
            st.session_state.upload_error = error.message
        st.rerun()

    if can_upload and not uploads:
        st.caption("No files selected? **Process Documents** loads the sample documents.")
    if can_upload:
        st.caption(f"Up to {info['max_upload_mb']} MB per file (the API's limit).")
    if job := st.session_state.pop("processed", None):
        st.success(f"✓ {job['chunks']} chunks from {len(job['files'])} file(s)")
        for result in job["files"]:
            if result["error"]:
                st.warning(f"{result['name']}: {result['error']}")
            elif result.get("action"):  # Section 17: added · updated · unchanged
                change = (f" (+{result['added']} −{result['removed']})"
                          if result["action"] == "updated" else "")
                st.caption(f"{result['name']}: {result['action']}{change}")
    if message := st.session_state.pop("upload_error", None):
        st.error(message)

    files = sorted({d["source"] for d in kb["documents"]})
    for n, doc in enumerate(kb["documents"]):
        locked = doc.get("group") not in (None, "everyone")  # Section 11: a group's only
        name, remove = st.columns([7, 1], vertical_alignment="center") if can_upload else (
            st.container(), None)
        name.markdown(f'<div class="kb-file">{"🔒" if locked else "📄"} '
                      f'{html.escape(doc["source"])}'
                      + (f' · {html.escape(doc["group"])}' if locked else "") + '</div>',
                      unsafe_allow_html=True)
        # Section 17: delete one document (DELETE /documents/{source})
        if remove is not None and remove.button("✕", key=f"delete-{n}",
                                                help=f"Delete {doc['source']}"):
            client.delete_document(doc["source"])
            st.rerun()
    st.metric("Document chunks", kb["total_chunks"])

    # Metadata filter: search only the chosen files (none chosen = search everything)
    search_in = st.multiselect("Search only in", files, placeholder="All documents")
    # Section 10: only one kind of passage, e.g. only tables
    content_in = st.multiselect("Only these passages", list(CONTENT_TYPES),
                                format_func=CONTENT_TYPES.get, placeholder="Text, tables, images")

    with st.expander("Settings"):
        server = info["settings"]
        st.caption(f"API: `{api.UiSettings().api_url}` · v{info['version']}")
        st.caption(f"Model: `{server['llm_model']}`  \nEmbeddings: `{server['embedding_model']}`")
        st.caption(f"Vector DB: `{server['vector_store']}` · collection `{server['collection']}`")
        st.caption(f"Chunking: `{server['chunking']}` · top-k {server['top_k']}")
        st.caption(f"Conversations: `{server['session_store']}`  \nMemory: `{server['memory']}`")
        st.caption(f"Web search: `{server['web_search']}`  \n"
                   f"Company database: `{server['sql_database']}`")
        if me is not None:
            st.caption(f"Users: `{server.get('auth', 'on')}`")
        if can_upload and st.button("🗑️ Clear knowledge base", width="stretch"):
            client.clear()  # DELETE /documents
            st.rerun()

        # Section 4: switch retrieval techniques live. The API sends the menus (GET /info)
        # and builds a graph for the options picked here (ChatRequest.options).
        choices, defaults = info["choices"], info["defaults"]

        def pick(label: str, field: str, help: str | None = None) -> str:
            values = choices[field]
            start = values.index(defaults[field]) if defaults[field] in values else 0
            return st.selectbox(label, values, index=start, help=help)

        st.markdown("**Retrieval**")
        options = {
            "retrieval_mode": pick("Search", "retrieval_mode",
                                   "hybrid = vector search + BM25 keyword search, merged with RRF"),
            "reranker": pick("Reranker", "reranker",
                             f"Fetch {server['fetch_k']} candidates, keep the best "
                             f"{server['top_k']}"),
            "query_transform": pick("Query transform", "query_transform"),
            "parent_context": st.toggle(
                "Send whole sections", value=bool(defaults["parent_context"]),
                help="Parent-document retrieval: the LLM sees the section around each hit"),
        }

        # Section 5: which version of prompts/rag_answer.*.yaml writes the answers.
        st.markdown("**Generation**")
        options["rag_prompt_version"] = pick(
            "Answer prompt", "rag_prompt_version",
            "The files in prompts/ on the server: compare how each version answers")
        prompts = {p["version"]: p for p in info["prompts"]}
        chosen = options["rag_prompt_version"]
        prompt = prompts.get(chosen) or info["prompts"][-1]  # "latest" = the newest file
        st.caption(prompt["description"])

        # Section 9: who decides the steps, and corrective RAG on or off
        st.markdown("**Agentic RAG**")
        options["orchestration"] = pick(
            "Orchestration", "orchestration",
            "workflow: the graph's fixed steps (route → search → grade → retry / web). "
            "agent: the LLM picks tools in a loop (ReAct)")
        options["grade_documents"] = st.toggle(
            "Grade passages (corrective RAG)", value=bool(defaults["grade_documents"]),
            disabled=options["orchestration"] == "agent",
            help=f"Workflow only. Nothing relevant → search again, then the web "
                 f"({server['corrective']})")

# ---------------------------------------------------------------
# Chat, or the Architecture view
# ---------------------------------------------------------------
view = st.radio("View", ["💬 Chat", "🧠 Memory", "🏗️ Architecture"], horizontal=True,
                label_visibility="collapsed")
if view == "🏗️ Architecture":
    render_architecture(info, options)  # how the app is built (ui/architecture.py)
    st.stop()  # don't show the chat below
if view == "🧠 Memory":  # Section 8: what the model will see of this conversation
    sid = st.session_state.session_id
    render_memory(client.session(sid) if sid else None)  # GET /sessions/{id}
    st.stop()

for message in st.session_state.messages:
    if message["role"] == "user":
        show_user(message["content"])
    else:
        show_assistant(message)

if kb["total_chunks"] == 0 and not st.session_state.messages:
    st.info(
        "No documents processed yet. You can still chat and ask general questions, "
        "but to ask about your documents "
        "click **Process Documents** in the sidebar."
    )

if question := st.chat_input("Ask anything, or ask about your documents..."):
    started = st.session_state.session_id is None
    if started:  # the first question: start a conversation
        try:
            open_session(client.create_session()["id"])  # POST /sessions
        except api.ApiError as error:
            cannot_connect(error)
    body = {
        "message": question,
        # Section 8: no history. The server has the conversation and adds this turn to it.
        "session_id": st.session_state.session_id,
        # only these files, only these kinds of passage (empty: everything)
        "filters": {key: value for key, value in
                    (("source", search_in), ("content_type", content_in)) if value} or None,
        "options": options,  # the retrieval settings picked in the sidebar
    }
    st.session_state.messages.append({"role": "user", "content": question})
    show_user(question)

    # POST /chat/stream: steps, then the answer as it is written, then the final result.
    start = time.perf_counter()
    with st.chat_message("assistant", avatar=BOT_AVATAR):
        live = st.empty()  # the streaming view; the finished message replaces it
        result = None
        try:
            with live.container():
                step, text_box, text = st.empty(), st.empty(), ""
                step.caption("Thinking…")
                for event, data in client.chat_stream(body):
                    if event == "step":
                        done = data.get("actions") or []  # Section 9: what just happened
                        step.caption(next_step(data["node"], data)
                                     + (f"  \n🧭 {done[-1]}" if done else ""))
                    elif event == "token":
                        text += data["text"]
                        text_box.markdown(text + " ▌")
                    elif event == "done":
                        result = data
                    elif event == "error":  # failed after the stream began
                        raise api.ApiError(None, data["code"], data["message"])
            if result is None:
                raise api.ApiError(None, "stream_cut", "The answer was cut off. Try again.")
            reply = {
                "role": "assistant",
                "content": result["answer"],
                "seconds": time.perf_counter() - start,
                "sources": result["sources"],
                # Show the search queries only when the transform changed them.
                "queries": [] if result["queries"] in ([], [question]) else result["queries"],
                "citations": result["citations"],
                "answerable": result["answerable"],
                "route": result["route"],  # Section 9: where it came from
                "actions": result["actions"],  # ...and what happened on the way
                "sql": result["sql"],
                "warnings": result.get("warnings") or [],  # Section 14
                "cached": result.get("cached"),  # Section 15: performance and cost
                "model": result.get("model"),
                "usage": result.get("usage"),
                "request_id": result.get("request_id"),  # Section 16: for 👍/👎
            }
        except api.ApiError as error:
            reply = {"role": "assistant", "content": f"⚠️ {error.message}", "error": True}
        st.session_state.messages.append(reply)
        with live.container():  # the same place, so the layout matches the next run
            assistant_body(reply)
    if started:
        st.rerun()  # redraw the sidebar: the new conversation joins the list
