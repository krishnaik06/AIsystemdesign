"""Section 11: users, tenants and access control.

The rule under test: a user finds ONLY their own tenant's chunks, in groups they belong
to, and only their own conversations, jobs and images. Each test tries to break it.
Offline: fake embeddings, a rule-based fake LLM, in-memory stores.
"""

import sqlite3
import time
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import SecretStr, ValidationError

from app.api.main import create_app
from app.api.services import build_services
from app.auth import (
    AccessDenied,
    InvalidToken,
    User,
    UserStore,
    allowed_routes,
    issue_token,
    read_token,
    scoped,
)
from app.config import Settings
from app.graph.agent import usable
from app.graph.nodes import make_route_node
from app.ingestion.pipeline import chunk_id, ingest
from app.memory import ConversationMemory
from app.memory.store import InMemorySessionStore, SqliteSessionStore
from app.providers.vectorstore import delete_chunks
from app.retrieval.corpus import Corpus
from app.retrieval.parents import ParentExpander
from app.retrieval.retriever import make_retriever
from app.tools.agent import make_tools

SECRET = "a-test-secret-that-is-long-enough-0123456789"
EMBEDDINGS = DeterministicFakeEmbedding(size=32)
LEAVE = "# Leave\n\n## Annual leave\n\nEvery full-time employee receives {days} days of leave.\n"
BANDS = "# Salary bands\n\n## Bands\n\nBand B3 pays between 94,000 and 130,000 USD a year.\n"
ANSWER = '{"answerable": true, "answer": "Here is what I found.", "citations": []}'


class RuleLLM(BaseChatModel):
    """Routes every question to `route`; answers every other prompt with ANSWER."""

    route: str = "documents"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = " ".join(str(m.content) for m in messages)
        reply = self.route if "You decide where a chatbot" in text else ANSWER
        return ChatResult(generations=[ChatGeneration(message=AIMessage(reply))])

    @property
    def _llm_type(self) -> str:
        return "rule"


# ---------------------------------------------------------------
# Who: users, keys, tokens
# ---------------------------------------------------------------
def test_api_keys_are_stored_only_as_hashes():
    store = UserStore.in_memory()
    alice = store.add("northwind", "alice", "admin", ["hr", "everyone"])
    key = store.new_key(alice.id)

    assert key.startswith("dm_") and len(key) > 40
    assert alice.groups == ("hr",) and alice.can_read() == ["everyone", "hr"]
    assert store.user_for_key(key) == alice
    stored = [row[0] for row in store.db.execute("SELECT key_hash FROM documind_api_keys")]
    assert key not in stored and len(stored[0]) == 64  # SHA-256, never the key itself
    assert store.user_for_key(key + "x") is None and store.user_for_key("sk-other") is None
    assert store.revoke_keys(alice.id) == 1 and store.user_for_key(key) is None


def test_names_are_checked_before_they_reach_metadata_or_folders():
    store = UserStore.in_memory()
    for tenant in ["../etc", "North Wind", "", "x" * 41]:
        with pytest.raises(ValueError):
            store.add(tenant, "alice")
    with pytest.raises(ValueError):
        store.add("northwind", "alice", role="owner")
    with pytest.raises(ValueError):
        store.add("northwind", "alice", groups=["HR team"])


def test_a_token_says_who_and_cannot_be_forged_or_reused_late():
    alice = User("northwind:alice", "northwind", "alice", "admin", ("hr",))
    token, seconds = issue_token(alice, SECRET, minutes=5)
    assert seconds == 300 and read_token(token, SECRET) == alice

    claims = jwt.decode(token, options={"verify_signature": False})  # readable by anyone
    for forged in [
        jwt.encode({**claims, "tenant": "bramblewood"}, "another-secret-" * 3, "HS256"),
        jwt.encode({**claims, "role": "admin"}, None, algorithm="none"),  # unsigned
        token[:-2] + ("AA" if not token.endswith("AA") else "BB"),  # a changed signature
        jwt.encode({**claims, "exp": int(time.time()) - 10}, SECRET, "HS256"),  # expired
        "not-a-token",
    ]:
        with pytest.raises(InvalidToken):
            read_token(forged, SECRET)


def test_auth_on_needs_a_long_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(_env_file=None, auth="on", jwt_secret="short")
    assert Settings(_env_file=None, auth="on", jwt_secret=SECRET).auth == "on"


# ---------------------------------------------------------------
# What: the scope
# ---------------------------------------------------------------
BOB = User("northwind:bob", "northwind", "bob", "member")
CAROL = User("bramblewood:carol", "bramblewood", "carol", "admin")


def test_the_scope_is_added_and_cannot_be_chosen_by_the_request():
    assert scoped({"content_type": ["table"]}, BOB) == {
        "content_type": ["table"], "tenant": "northwind", "group": ["everyone"]}
    assert scoped(None, None) is None and scoped({"source": "a"}, None) == {"source": "a"}
    for sneaky in [{"tenant": "bramblewood"}, {"group": ["hr"]}]:
        with pytest.raises(AccessDenied):
            scoped(sneaky, BOB)


def test_the_database_belongs_to_one_tenant():
    assert "database" in allowed_routes(BOB, "northwind")
    assert "database" not in allowed_routes(CAROL, "northwind")
    assert allowed_routes(None, "northwind") is None  # AUTH=off: everything

    route = make_route_node(RuleLLM(route="database"), {"documents", "chat", "database"})
    update = route({"question": "How many people work in Berlin?", "routes": ["documents"]})
    assert update["route"] == "documents" and "not allowed" in update["actions"][0]


def test_the_agent_never_sees_a_tool_its_user_may_not_use():
    database = type("Db", (), {"schema": lambda self: "CREATE TABLE t (x)"})()
    tools = make_tools(make_retriever(InMemoryVectorStore(EMBEDDINGS), Settings(
        _env_file=None)), database=database)
    assert [t.name for t in usable(tools, None)] == ["search_documents", "query_database"]
    assert [t.name for t in usable(tools, ["chat", "documents", "web"])] == ["search_documents"]


# ---------------------------------------------------------------
# Where: ingestion and the vector store
# ---------------------------------------------------------------
def write(folder: Path, name: str, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")
    return folder


@pytest.fixture
def tenants(settings, tmp_path) -> InMemoryVectorStore:
    """Two companies with a file of the SAME name, plus an HR-only file at Northwind."""
    store = InMemoryVectorStore(EMBEDDINGS)
    ingest(write(tmp_path / "nw", "handbook.md", LEAVE.format(days=24)), store, settings,
           tenant="northwind")
    ingest(write(tmp_path / "hr", "bands.md", BANDS), store, settings,
           tenant="northwind", group="hr")
    ingest(write(tmp_path / "bw", "handbook.md", LEAVE.format(days=30)), store, settings,
           tenant="bramblewood")
    return store


def stored(store) -> list[dict]:
    return [r["metadata"] for r in store.store.values()]


def test_every_chunk_is_stamped_and_same_named_files_do_not_overwrite(tenants):
    assert sorted((m["tenant"], m["group"], m["source"]) for m in stored(tenants)) == [
        ("bramblewood", "everyone", "handbook.md"), ("northwind", "everyone", "handbook.md"),
        ("northwind", "hr", "bands.md")]
    same = Document("x", metadata={"source": "handbook.md", "tenant": "northwind"})
    other = Document("x", metadata={"source": "handbook.md", "tenant": "bramblewood"})
    assert chunk_id(same) != chunk_id(other)


def test_search_with_auth_on_fails_closed_without_a_scope(settings, tenants):
    retriever = make_retriever(tenants, settings.model_copy(update={"auth": "on"}))
    with pytest.raises(PermissionError, match="tenant"):
        retriever.invoke("leave")
    found = retriever.invoke("leave", filters=scoped(None, BOB))
    assert found and {d.metadata["tenant"] for d in found} == {"northwind"}
    assert {d.metadata["group"] for d in found} == {"everyone"}  # bob is not in hr


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_both_searches_keep_to_the_scope(settings, tenants, mode):
    retriever = make_retriever(tenants, settings.model_copy(update={"retrieval_mode": mode}))
    for user, sources in [(CAROL, {("bramblewood", "handbook.md")}),
                          (User("northwind:alice", "northwind", "alice", "admin", ("hr",)),
                           {("northwind", "handbook.md"), ("northwind", "bands.md")})]:
        found = retriever.invoke("salary bands leave", filters=scoped(None, user))
        assert {(d.metadata["tenant"], d.metadata["source"]) for d in found} == sources


def test_parent_sections_are_never_joined_across_tenants(tenants):
    hit = next(Document(r["text"], metadata=r["metadata"]) for r in tenants.store.values()
               if r["metadata"]["tenant"] == "bramblewood")
    parent = ParentExpander(Corpus(tenants)).expand([hit])[0]
    assert "30 days" in parent.page_content and "24 days" not in parent.page_content


def test_deleting_one_tenant_leaves_the_others(tenants):
    delete_chunks(tenants, {"tenant": "northwind"})
    assert {m["tenant"] for m in stored(tenants)} == {"bramblewood"}


# ---------------------------------------------------------------
# Sessions: each user's own
# ---------------------------------------------------------------
def test_an_old_session_database_gets_an_owner_column(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE documind_sessions (id TEXT PRIMARY KEY, title TEXT NOT NULL, "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, summary TEXT NOT NULL "
                "DEFAULT '', summarized INTEGER NOT NULL DEFAULT 0)")
    old.execute("INSERT INTO documind_sessions (id, title, created_at, updated_at) "
                "VALUES ('s1', 'before', 't', 't')")
    old.commit()
    old.close()

    store = SqliteSessionStore(sqlite3.connect(path, check_same_thread=False))
    mine = store.create("mine", owner="northwind:bob")
    assert store.get("s1").owner == ""  # nobody's: no signed-in user sees it
    assert [s.id for s in store.list(owner="northwind:bob")] == [mine.id]
    assert {s.id for s in store.list()} == {"s1", mine.id}


# ---------------------------------------------------------------
# The API, end to end
# ---------------------------------------------------------------
@pytest.fixture
def api(settings, tenants, tmp_path):
    """An AUTH=on server with alice (northwind admin, hr), bob (northwind member) and
    carol (bramblewood admin). Yields (client, {name: api key}, services)."""
    on = settings.model_copy(update={
        "auth": "on", "jwt_secret": SecretStr(SECRET), "reranker": "none",
        "retrieval_mode": "vector", "query_transform": "none", "top_k": 10,
        "upload_dir": str(tmp_path / "uploads"), "image_dir": str(tmp_path / "images")})
    users = UserStore.in_memory()
    keys = {}
    for tenant, name, role, groups in [("northwind", "alice", "admin", ["hr"]),
                                       ("northwind", "bob", "member", []),
                                       ("bramblewood", "carol", "admin", [])]:
        keys[name] = users.new_key(users.add(tenant, name, role, groups).id)
    services = build_services(on, llm=RuleLLM(), vector_store=tenants, users=users,
                              memory=ConversationMemory(InMemorySessionStore()))
    with TestClient(create_app(services), raise_server_exceptions=False) as client:
        yield client, keys, services


def key(keys: dict, name: str) -> dict:
    return {"X-API-Key": keys[name]}


def sources(client, headers, message="leave and salary bands", **body) -> set[str]:
    response = client.post("/chat", headers=headers, json={"message": message, **body})
    assert response.status_code == 200, response.text
    return {s["text"].strip().splitlines()[-1] for s in response.json()["sources"]}


def test_nothing_without_signing_in(api):
    client, _, _ = api
    assert client.get("/health").json()["auth"] == "on"  # open: tells clients to sign in
    for method, path in [("GET", "/documents"), ("GET", "/sessions"), ("GET", "/info"),
                         ("POST", "/chat"), ("GET", "/me")]:
        response = client.request(method, path, json={"message": "hi"})
        assert response.status_code == 401, path
        assert response.json()["error"]["code"] == "not_authenticated"
    response = client.get("/documents", headers={"X-API-Key": "dm_not-a-real-key"})
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_a_key_buys_a_token_and_the_token_says_who(api):
    client, keys, _ = api
    response = client.post("/auth/token", headers=key(keys, "alice"))
    body = response.json()
    assert response.status_code == 200 and body["token_type"] == "bearer"
    assert body["user"] == {"id": "northwind:alice", "tenant": "northwind", "name": "alice",
                            "role": "admin", "groups": ["everyone", "hr"], "database": True}
    bearer = {"Authorization": f"Bearer {body['access_token']}"}
    assert client.get("/me", headers=bearer).json()["id"] == "northwind:alice"

    tampered = {"Authorization": f"Bearer {body['access_token'][:-3]}abc"}
    response = client.get("/me", headers=tampered)
    assert (response.status_code, response.json()["error"]["code"]) == (401, "invalid_token")
    assert client.post("/auth/token").status_code == 401


def test_each_user_finds_only_their_tenant_and_groups(api):
    client, keys, _ = api
    alice, bob, carol = (key(keys, n) for n in ("alice", "bob", "carol"))
    assert sources(client, alice) == {
        "Every full-time employee receives 24 days of leave.",
        "Band B3 pays between 94,000 and 130,000 USD a year."}
    assert sources(client, bob) == {"Every full-time employee receives 24 days of leave."}
    assert sources(client, carol) == {"Every full-time employee receives 30 days of leave."}


def test_a_request_cannot_widen_its_own_scope(api):
    client, keys, _ = api
    response = client.post("/chat", headers=key(keys, "bob"), json={
        "message": "bands", "filters": {"tenant": ["bramblewood"]}})
    assert response.status_code == 422  # not even a field of Filters
    # and the service refuses it too, should a client get past the schema:
    with pytest.raises(AccessDenied):
        scoped({"group": ["hr"]}, BOB)


def test_streaming_keeps_to_the_scope_too(api):
    client, keys, _ = api
    response = client.post("/chat/stream", headers=key(keys, "carol"),
                           json={"message": "leave"})
    done = [line for line in response.text.splitlines() if "30 days" in line]
    assert response.status_code == 200 and done and "24 days" not in response.text


def test_conversations_belong_to_their_user(api):
    client, keys, _ = api
    alice, bob = key(keys, "alice"), key(keys, "bob")
    sid = client.post("/sessions", headers=alice, json={"title": "mine"}).json()["id"]
    client.post("/chat", headers=alice, json={"message": "leave", "session_id": sid})

    assert [s["id"] for s in client.get("/sessions", headers=alice).json()["sessions"]] == [sid]
    assert client.get("/sessions", headers=bob).json()["sessions"] == []
    for method, path, body in [("GET", f"/sessions/{sid}", None),
                               ("DELETE", f"/sessions/{sid}", None),
                               ("POST", "/chat", {"message": "and?", "session_id": sid})]:
        response = client.request(method, path, headers=bob, json=body)
        assert (response.status_code, response.json()["error"]["code"]) == (
            404, "session_not_found"), path  # 404, not 403: the id stays a secret
    assert len(client.get(f"/sessions/{sid}", headers=alice).json()["messages"]) == 2


def test_documents_jobs_and_clearing_stay_in_the_tenant(api):
    client, keys, services = api
    alice, bob, carol = (key(keys, n) for n in ("alice", "bob", "carol"))
    listed = client.get("/documents", headers=bob).json()["documents"]
    assert [(d["source"], d["group"]) for d in listed] == [("handbook.md", "everyone")]
    assert {d["group"] for d in client.get("/documents", headers=alice).json()["documents"]} \
        == {"everyone", "hr"}

    upload = {"files": [("files", ("new.md", b"# New\n\nA new policy.\n"))]}
    assert client.post("/documents", headers=bob, **upload).status_code == 403  # a member
    response = client.post("/documents", headers=carol, data={"group": "hr"}, **upload)
    assert response.status_code == 403  # carol is not in hr: she could never read it back
    job = client.post("/documents", headers=carol, **upload).json()
    assert client.get(f"/jobs/{job['id']}", headers=carol).json()["status"] == "done"
    assert client.get(f"/jobs/{job['id']}", headers=alice).status_code == 404
    assert (Path(services.documents.upload_dir) / "bramblewood" / "new.md").exists()

    assert client.delete("/documents", headers=bob).status_code == 403
    assert client.delete("/documents", headers=alice).status_code == 204
    assert client.get("/documents", headers=alice).json()["documents"] == []
    assert {d["source"] for d in client.get("/documents", headers=carol).json()["documents"]} \
        == {"handbook.md", "new.md"}


def test_images_are_served_only_to_their_tenant(api, tmp_path):
    client, keys, _ = api
    folder = tmp_path / "images" / "northwind"
    folder.mkdir(parents=True)
    (folder / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert client.get("/images/chart.png", headers=key(keys, "bob")).status_code == 200
    assert client.get("/images/chart.png", headers=key(keys, "carol")).status_code == 404
