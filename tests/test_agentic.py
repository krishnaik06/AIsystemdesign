"""Section 9: agentic RAG, tested OFFLINE.

    the tools          the database's safety walls · text-to-SQL · web search backends
    the workflow       four routes · grade → retry → web fallback · a route that is off
    the agent          tool calls in a loop · errors sent back to the model · a step limit
    the API            the new response fields · per-request orchestration · /info

The web is a fake (FakeWeb), the database a temporary SQLite file, and the LLMs are
scripted: each test lists the replies, in the order the graph asks for them.
"""

import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel, FakeListChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import ValidationError

from app.api.main import create_app
from app.api.services import ChatService, DocumentService, Services, build_services
from app.config import Settings
from app.generation.generator import (
    NO_ANSWER,
    classify_question,
    grade_documents,
    parse_grades,
    write_sql,
)
from app.generation.streaming import stream_graph
from app.graph.agent import build_agent_graph
from app.graph.builder import build_graph, graph_from_store
from app.graph.nodes import make_grade_node
from app.tools import web as web_module
from app.tools.agent import make_tools
from app.tools.database import SqlDatabase, UnsafeQuery, check_sql
from app.tools.web import DuckDuckGoSearch, TavilySearch, WebSearchError, get_web_search

LEAVE = "Every full-time employee receives 24 days of paid leave per calendar year."
DRESS = "Smart casual is fine in every office."


def as_json(answer: str, *citations: tuple[int, str], answerable: bool = True) -> str:
    return json.dumps({"answerable": answerable, "answer": answer,
                       "citations": [{"passage": n, "quote": q} for n, q in citations]})


def grades(*relevant: int, reason: str = "checked") -> str:
    return json.dumps({"reason": reason, "relevant": list(relevant)})


class FixedRetriever(BaseRetriever):
    """Returns the same passages for every query, and remembers the queries."""

    documents: list[Document] = []
    queries: list[str] = []

    def _get_relevant_documents(self, query, *, run_manager):
        self.queries.append(query)
        return self.documents


def retriever(*texts: str) -> FixedRetriever:
    docs = [Document(t, metadata={"source": "handbook.md", "section": "Leave"}) for t in texts]
    return FixedRetriever(documents=docs, queries=[])


class FakeWeb:
    """A web search with no network: one page per query, or an error."""

    name = "fake-web"

    def __init__(self, fail: bool = False):
        self.fail, self.queries = fail, []

    def search(self, query: str, k: int) -> list[Document]:
        self.queries.append(query)
        if self.fail:
            raise WebSearchError("rate limited")
        return [web_module.web_document("Berlin weather", "https://example.com/weather",
                                        "Berlin: 4°C and cloudy today.")]


class ScriptedModel(BaseChatModel):
    """A chat model that can CALL TOOLS: it replies with the given messages, in order.

    FakeListChatModel can only reply with text; the agent needs tool calls. It also
    refuses structured output, like the fakes elsewhere, so generate and grade fall back
    to their lenient text parsers.
    """

    replies: list[AIMessage]
    seen: list = []  # the messages of every call, to check what the model was shown
    tools: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self.replies[len(self.seen) - 1])])

    def bind_tools(self, tools, **kwargs):
        self.tools = tools
        return self

    def with_structured_output(self, schema, **kwargs):
        raise NotImplementedError

    @property
    def _llm_type(self) -> str:
        return "scripted"


def call(name: str, call_id: str = "c1", **args) -> AIMessage:
    """An AI message that asks for one tool call."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def database(tmp_path) -> SqlDatabase:
    return SqlDatabase(tmp_path / "northwind.db")


# ---------------------------------------------------------------
# The company database: text-to-SQL, run safely
# ---------------------------------------------------------------
def test_database_is_built_from_the_seed_and_answers_selects(database):
    assert not database.path.exists()
    schema = database.schema()  # created on first use
    assert database.path.exists()
    assert "CREATE TABLE employees" in schema
    assert "'full-time', 'part-time' or 'contractor'" in schema  # comments guide the LLM
    result = database.run("SELECT COUNT(*) AS n FROM employees WHERE contract = 'part-time'")
    assert result.columns == ["n"] and result.rows == [(4,)]


@pytest.mark.parametrize("sql", [
    "DELETE FROM employees",                              # wall 1: not a SELECT
    "SELECT 1; DROP TABLE offices",                       # wall 1: two statements
    "ATTACH DATABASE 'other.db' AS other",                # wall 1
    "PRAGMA table_info(employees)",                       # wall 1
    "WITH gone AS (SELECT 1) DELETE FROM employees",      # passes wall 1, stopped by wall 3
    "SELECT * FROM pragma_table_info('employees')",       # a PRAGMA in disguise: wall 3
])
def test_unsafe_queries_are_refused(database, sql):
    with pytest.raises((UnsafeQuery, sqlite3.DatabaseError)):
        database.run(sql)
    assert database.run("SELECT COUNT(*) FROM employees").rows == [(31,)]  # nothing changed


def test_the_file_is_read_only_even_without_the_other_walls(database):
    connection = database.connect()
    connection.set_authorizer(None)  # take wall 3 down: wall 2 still holds
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM employees")
    connection.close()


def test_long_results_are_capped(tmp_path):
    database = SqlDatabase(tmp_path / "n.db", max_rows=5)
    result = database.run("SELECT name FROM employees")
    assert len(result.rows) == 5 and result.truncated
    assert result.as_table().endswith("(only the first 5 rows)")


def test_a_result_becomes_a_citable_passage(database):
    sql = "SELECT name FROM employees WHERE job_title = 'CFO'"
    document = database.document(sql, database.run(sql))
    assert "SELECT name" in document.page_content and "| Robert Chen |" in document.page_content
    assert document.metadata == {"source": "northwind.db", "section": "SQL query",
                                 "origin": "database", "file_type": "sql"}


def test_check_sql_strips_one_trailing_semicolon():
    assert check_sql("  SELECT 1; ") == "SELECT 1"


def test_write_sql_takes_the_query_out_of_a_markdown_fence():
    llm = FakeListChatModel(responses=["Here you go:\n```sql\nSELECT 1\n```"])
    assert write_sql(llm, "anything", "CREATE TABLE t (x)") == "SELECT 1"


# ---------------------------------------------------------------
# Web search
# ---------------------------------------------------------------
def test_tavily_sends_the_key_and_returns_pages_as_documents():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tvly-test"
        assert json.loads(request.content)["max_results"] == 2
        return httpx.Response(200, json={"results": [
            {"title": "Page", "url": "https://a.example", "content": "Text."}]})

    search = TavilySearch("tvly-test", httpx.Client(transport=httpx.MockTransport(handler)))
    [page] = search.search("q", 2)
    assert page.page_content == "Page\nText."
    assert page.metadata == {"source": "https://a.example", "section": "Page",
                             "origin": "web", "file_type": "web"}


def test_a_failed_web_search_raises_one_error_type():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(401)))
    with pytest.raises(WebSearchError, match="Tavily"):
        TavilySearch("bad", client).search("q", 2)


def test_duckduckgo_results_become_documents(monkeypatch):
    class FakeDDGS:
        def text(self, query, max_results):
            return [{"title": "T", "href": "https://b.example", "body": "B"}] * 5

    monkeypatch.setattr("ddgs.DDGS", FakeDDGS)
    pages = DuckDuckGoSearch().search("q", 3)
    assert len(pages) == 3 and pages[0].metadata["source"] == "https://b.example"


def test_the_web_search_factory(settings):
    assert get_web_search(settings) is None  # tests: WEB_SEARCH=off
    duck = get_web_search(settings.model_copy(update={"web_search": "duckduckgo"}))
    assert isinstance(duck, DuckDuckGoSearch)


def test_settings_check_the_agentic_options():
    with pytest.raises(ValidationError, match="TAVILY_API_KEY"):
        Settings(_env_file=None, web_search="tavily")
    with pytest.raises(ValidationError, match="MAX_RETRIES"):
        Settings(_env_file=None, max_retries=-1)


# ---------------------------------------------------------------
# The router: four routes
# ---------------------------------------------------------------
@pytest.mark.parametrize(("reply", "route"), [
    ("documents", "documents"), ("Database.", "database"), ("web", "web"),
    ("chat", "chat"), ("I'm not sure", "documents"),
])
def test_the_router_has_four_routes_and_falls_back_to_documents(reply, route):
    assert classify_question(FakeListChatModel(responses=[reply]), "anything") == route


def test_a_route_that_is_switched_off_becomes_documents():
    # The router wants the web, but this graph has no web search.
    llm = FakeListChatModel(responses=["web", as_json("You get 24 days [1].", (1, "24 days"))])
    result = build_graph(llm, retriever(LEAVE)).invoke({"question": "Weather in Berlin?"})
    assert result["route"] == "documents"
    assert result["actions"][0] == "route → documents (web is switched off)"


# ---------------------------------------------------------------
# Corrective RAG: grade → retry → web fallback
# ---------------------------------------------------------------
def corrective(llm, docs: FixedRetriever, web=None, max_retries: int = 1):
    return build_graph(llm, docs, grade=True, max_retries=max_retries, web=web)


def test_relevant_passages_go_straight_to_the_answer():
    llm = FakeListChatModel(responses=[
        "documents", grades(1), as_json("You get 24 days [1].", (1, "24 days of paid leave"))])
    result = corrective(llm, retriever(LEAVE, DRESS)).invoke({"question": "How much PTO?"})
    assert result["answer"] == "You get 24 days [1]."
    assert [d.page_content for d in result["documents"]] == [LEAVE]  # only the relevant one
    assert result["grade"] == {"relevant": 1, "total": 2, "reason": "checked"}
    assert result["attempts"] == 1
    assert result["actions"] == ["route → documents", 'search documents: "How much PTO?" → 2 '
                                 "candidates", "grade → 1 of 2 passages relevant: checked"]


def test_nothing_relevant_searches_again_with_a_new_query():
    docs = retriever(LEAVE)
    llm = FakeListChatModel(responses=[
        "documents", grades(), "annual paid leave days", grades(1),
        as_json("You get 24 days [1].", (1, "24 days"))])
    result = corrective(llm, docs).invoke({"question": "How much PTO?"})
    assert docs.queries == ["How much PTO?", "annual paid leave days"]  # the retry searched
    assert result["attempts"] == 2 and result["answer"] == "You get 24 days [1]."
    assert 'retry → new query "annual paid leave days"' in result["actions"]


def test_still_nothing_falls_back_to_the_web():
    web = FakeWeb()
    llm = FakeListChatModel(responses=[
        "documents", grades(), "another query", grades(),
        as_json("According to example.com it is 4°C [1].", (1, "4°C and cloudy"))])
    result = corrective(llm, retriever(DRESS), web=web).invoke({"question": "Berlin weather?"})
    assert web.queries == ["Berlin weather?"]
    assert result["documents"][0].metadata["origin"] == "web"
    assert result["citations"][0]["verified"] is True
    assert result["actions"][-1] == 'search web (fake-web): "Berlin weather?" → 1 page'


def test_without_the_web_it_says_i_dont_know_without_another_llm_call():
    llm = FakeListChatModel(responses=["documents", grades(), "another query", grades()])
    result = corrective(llm, retriever(DRESS)).invoke({"question": "Berlin weather?"})
    assert result["answer"] == NO_ANSWER and result["answerable"] is False
    assert llm.i == 0  # all 4 replies used once (FakeListChatModel starts over at the end)


def test_max_retries_zero_falls_back_at_once():
    web = FakeWeb()
    llm = FakeListChatModel(responses=["documents", grades(), as_json("From the web [1].")])
    corrective(llm, retriever(DRESS), web=web, max_retries=0).invoke({"question": "q"})
    assert web.queries == ["q"]


def test_weak_passages_are_graded_without_an_llm_call():
    weak = [Document(DRESS, metadata={"source": "a.md", "rerank_score": 1.0})]
    node = make_grade_node(llm=None, min_relevance=3.0)  # no LLM: calling one would crash
    update = node({"question": "q", "documents": weak})
    assert update["documents"] == [] and update["grade"]["total"] == 1


@pytest.mark.parametrize(("reply", "relevant"), [
    (grades(2, 3), [2, 3]),
    ("Passages 1 and 3 help.", [1, 3]),
    (grades(1, 9), [1]),  # a passage that doesn't exist is dropped
    ("None of them.", []),
])
def test_grades_are_read_leniently(reply, relevant):
    docs = [Document(t) for t in ("a", "b", "c")]
    assert grade_documents(FakeListChatModel(responses=[reply]), "q", docs).relevant == relevant


def test_parse_grades_reads_json_in_a_fence():
    assert parse_grades('```json\n{"reason": "r", "relevant": [2]}\n```').relevant == [2]


# ---------------------------------------------------------------
# The web and database routes
# ---------------------------------------------------------------
def test_the_web_route_answers_from_web_pages():
    web = FakeWeb()
    llm = FakeListChatModel(responses=["web", as_json("4°C [1].", (1, "4°C and cloudy"))])
    result = build_graph(llm, retriever(LEAVE), web=web).invoke({"question": "Berlin weather?"})
    assert result["route"] == "web" and result["answer"] == "4°C [1]."
    assert result["documents"][0].metadata["source"] == "https://example.com/weather"


def test_a_failed_web_search_means_i_dont_know_not_an_error():
    llm = FakeListChatModel(responses=["web"])
    graph = build_graph(llm, retriever(LEAVE), web=FakeWeb(fail=True))
    result = graph.invoke({"question": "Berlin weather?"})
    assert result["answer"] == NO_ANSWER
    assert result["actions"][-1] == "search web: failed (rate limited)"


def test_the_database_route_runs_the_sql_and_cites_the_result(database):
    sql = "SELECT COUNT(*) AS employees FROM employees"
    llm = FakeListChatModel(responses=[
        "database", sql, as_json("Northwind has 31 employees [1].", (1, "| 31 |"))])
    graph = build_graph(llm, retriever(LEAVE), database=database)
    result = graph.invoke({"question": "How many people work here?"})
    assert result["route"] == "database" and result["sql"] == sql
    assert result["documents"][0].metadata["origin"] == "database"
    assert result["citations"][0]["verified"] is True
    assert result["actions"] == ["route → database", "query database → 1 row"]


def test_a_failing_query_is_fixed_once_with_the_error_message(database):
    llm = FakeListChatModel(responses=[
        "database", "SELECT COUNT(*) FROM staff", "SELECT COUNT(*) FROM employees",
        as_json("31 [1].")])
    result = build_graph(llm, retriever(LEAVE), database=database).invoke({"question": "q"})
    assert result["sql"] == "SELECT COUNT(*) FROM employees"
    assert result["actions"][1] == ("query database: failed (no such table: staff), "
                                    "fixing the query")


def test_a_question_the_database_cannot_answer(database):
    llm = FakeListChatModel(responses=["database", "NONE"])
    result = build_graph(llm, retriever(LEAVE), database=database).invoke({"question": "q"})
    assert result["answer"] == NO_ANSWER
    assert result["actions"][-1] == "query database: it can't answer this"


def test_the_graph_has_only_the_parts_that_are_switched_on(database):
    llm = FakeListChatModel(responses=["x"])
    plain = set(build_graph(llm, retriever(LEAVE)).get_graph().nodes)
    full = set(build_graph(llm, retriever(LEAVE), grade=True, web=FakeWeb(),
                           database=database).get_graph().nodes)
    assert plain == {"__start__", "route", "chat", "transform", "retrieve", "rerank",
                     "generate", "__end__"}  # Section 8's graph, exactly
    assert full - plain == {"grade", "retry", "web_search", "database"}


# ---------------------------------------------------------------
# The agent: the LLM decides (ReAct)
# ---------------------------------------------------------------
def agent_graph(llm, docs=None, web=None, database=None, max_steps: int = 6):
    def tools(filters):
        return make_tools(docs or retriever(LEAVE), web=web, database=database, filters=filters)

    return build_agent_graph(llm, tools, max_steps=max_steps)


def test_the_agent_searches_then_generate_writes_the_cited_answer():
    llm = ScriptedModel(replies=[
        call("search_documents", query="paid leave days"),
        AIMessage("DONE"),
        AIMessage(as_json("You get 24 days [1].", (1, "24 days of paid leave")))])
    result = agent_graph(llm).invoke({"question": "How much PTO?"})
    assert result["route"] == "agent" and result["answer"] == "You get 24 days [1]."
    assert result["citations"][0]["verified"] is True
    assert result["actions"] == ['agent → search_documents("paid leave days")',
                                 "search_documents → 1 passage", "agent → done"]
    # The 2nd call saw the tool's result: Reason → Act → Observe
    observed = llm.seen[1][-1]
    assert isinstance(observed, ToolMessage) and LEAVE in observed.content
    assert [t.name for t in llm.tools] == ["search_documents"]  # no web, no database here


def test_the_agent_answers_small_talk_itself_without_tools():
    llm = ScriptedModel(replies=[AIMessage("Hello! Ask me about the company.")])
    result = agent_graph(llm).invoke({"question": "Hi"})
    assert result["answer"] == "Hello! Ask me about the company."
    assert result["documents"] == [] and len(llm.seen) == 1  # generate never ran


def test_the_agent_reads_a_sql_error_and_fixes_its_query(database):
    llm = ScriptedModel(replies=[
        call("query_database", sql="SELECT COUNT(*) FROM staff"),
        call("query_database", "c2", sql="SELECT COUNT(*) FROM employees"),
        AIMessage("DONE"),
        AIMessage(as_json("31 employees [1].", (1, "| 31 |")))])
    result = agent_graph(llm, database=database).invoke({"question": "Headcount?"})
    assert "no such table: staff" in llm.seen[1][-1].content  # the error went back to it
    assert result["sql"] == "SELECT COUNT(*) FROM employees"
    assert result["actions"][1] == "query_database → error"
    assert "CREATE TABLE employees" in llm.tools[1].description  # the schema, for the model


def test_the_agent_can_use_two_tools_for_one_question(database):
    llm = ScriptedModel(replies=[
        AIMessage("", tool_calls=[
            {"name": "search_documents", "args": {"query": "leave"}, "id": "a"},
            {"name": "query_database", "args": {"sql": "SELECT COUNT(*) FROM offices"},
             "id": "b"}]),
        AIMessage("DONE"), AIMessage(as_json("24 days [1], 5 offices [2]."))])
    result = agent_graph(llm, database=database).invoke({"question": "Leave and offices?"})
    assert [d.metadata["source"] for d in result["documents"]] == ["handbook.md", "northwind.db"]


def test_the_agent_stops_after_max_steps():
    llm = ScriptedModel(replies=[call("search_documents", f"c{i}", query=f"q{i}")
                                 for i in range(3)] + [AIMessage(as_json("24 days [1]."))])
    result = agent_graph(llm, max_steps=2).invoke({"question": "q"})
    assert len(llm.seen) == 4  # 3 agent turns (2 rounds of tools, then stopped) + generate
    assert "agent → stopped after 2 rounds" in result["actions"]
    assert result["answer"] == "24 days [1]."  # what it found so far is still used


def test_an_unknown_tool_is_reported_to_the_model():
    llm = ScriptedModel(replies=[call("search_intranet", query="x"), AIMessage("DONE")])
    result = agent_graph(llm).invoke({"question": "q"})
    assert "no tool named search_intranet" in llm.seen[1][-1].content
    assert result["answer"] == NO_ANSWER  # found nothing: "I don't know"


def test_the_agent_streams_steps_like_the_workflow():
    llm = ScriptedModel(replies=[call("search_documents", query="leave"), AIMessage("DONE"),
                                 AIMessage(as_json("24 days [1]."))])
    events = list(stream_graph(agent_graph(llm), {"question": "q"}))
    assert [e.node for e in events if e.kind == "step"] == ["agent", "tools", "agent",
                                                            "generate"]
    assert events[-1].data["answer"] == "24 days [1]."
    # The final state keeps EVERY action: the reducer appended them (not only the last one)
    assert events[-1].data["actions"] == ['agent → search_documents("leave")',
                                          "search_documents → 1 passage", "agent → done"]


def test_orchestration_agent_builds_the_agent_graph(settings):
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    chosen = settings.model_copy(update={"orchestration": "agent", "reranker": "none"})
    nodes = set(graph_from_store(store, ScriptedModel(replies=[]), chosen).get_graph().nodes)
    assert nodes == {"__start__", "agent", "tools", "generate", "__end__"}


# ---------------------------------------------------------------
# The API
# ---------------------------------------------------------------
def client_for(settings, graph, llm) -> TestClient:
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    services = Services(settings, ChatService(graph), DocumentService(store, settings, llm))
    return TestClient(create_app(services), raise_server_exceptions=False)


def test_the_api_returns_actions_sql_and_where_each_source_came_from(settings, database):
    sql = "SELECT COUNT(*) AS n FROM offices"
    llm = FakeListChatModel(responses=["database", sql, as_json("5 offices [1].")])
    graph = build_graph(llm, retriever(LEAVE), database=database)
    with client_for(settings, graph, llm) as client:
        body = client.post("/chat", json={"message": "How many offices?"}).json()
    assert body["route"] == "database" and body["sql"] == sql
    assert body["actions"] == ["route → database", "query database → 1 row"]
    assert body["sources"][0]["origin"] == "database" and body["sources"][0]["url"] is None


def test_stream_steps_carry_the_actions(settings):
    llm = FakeListChatModel(responses=["documents", grades(1), as_json("24 days [1].")])
    graph = corrective(llm, retriever(LEAVE))
    with client_for(settings, graph, llm) as client:
        text = client.post("/chat/stream", json={"message": "PTO?"}).text
    assert 'event: step\ndata: {"node": "grade", "actions": ["grade → 1 of 1' in text


def test_a_request_can_switch_to_the_agent(settings):
    llm = ScriptedModel(replies=[AIMessage("Hi there!")])
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=8))
    services = build_services(settings, llm=llm, vector_store=store)
    with TestClient(create_app(services)) as client:
        info = client.get("/info").json()
        body = client.post("/chat", json={"message": "Hi",
                                          "options": {"orchestration": "agent"}}).json()
    assert info["choices"]["orchestration"] == ["workflow", "agent"]
    assert info["defaults"]["orchestration"] == "workflow"
    assert info["settings"]["web_search"] == "off" and info["settings"]["sql_database"] == "off"
    assert body["route"] == "agent" and body["answer"] == "Hi there!"
