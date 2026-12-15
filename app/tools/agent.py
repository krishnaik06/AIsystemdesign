"""
The agent's tools: the same three sources, described so an LLM can call them.

A LangChain tool is a function + a name + a description + an argument schema. With
llm.bind_tools(tools), the model sees the descriptions and may answer with a TOOL CALL,
{"name": "search_documents", "args": {"query": "..."}}, instead of text. Our code then
runs the function and sends the result back. The model never runs anything itself.

response_format="content_and_artifact": each tool returns (text, documents). The TEXT
goes back to the model; the DOCUMENTS (the "artifact") are kept by the graph, so the
final answer can cite them exactly like in the workflow.
"""

import sqlite3
from collections.abc import Callable

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, StructuredTool

from app.ingestion.metadata import source_label
from app.retrieval.filters import Filters
from app.retrieval.parents import ParentExpander
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import retrieve as retrieve_chunks
from app.tools.database import SqlDatabase, UnsafeQuery
from app.tools.web import WebSearch, WebSearchError

ToolResult = tuple[str, list[Document]]


def as_text(documents: list[Document]) -> str:
    """What the model reads: each passage with its source. (Numbers come later, in generate.)"""
    if not documents:
        return "Nothing found."
    return "\n\n".join(f"(source: {source_label(d.metadata)})\n{d.page_content}"
                       for d in documents)


def make_tools(
    retriever: BaseRetriever,
    *,
    reranker: Reranker | None = None,
    top_k: int | None = None,
    parents: ParentExpander | None = None,
    web: WebSearch | None = None,
    web_results: int = 4,
    database: SqlDatabase | None = None,
    filters: Filters | None = None,
) -> list[BaseTool]:
    """The tools this server has: documents always; the web and the database if switched on."""

    def search_documents(query: str) -> ToolResult:
        documents = retrieve_chunks(retriever, query, filters)
        if reranker is not None and top_k is not None:
            documents = reranker.rerank(query, documents, top_k)
        elif top_k is not None:
            documents = documents[:top_k]
        if parents is not None:
            documents = parents.expand(documents)
        return as_text(documents), documents

    tools = [StructuredTool.from_function(
        search_documents, response_format="content_and_artifact",
        description="Search the company's documents (policies, benefits, leave, IT and "
                    "security rules, travel and expenses, offices, the annual report with "
                    "its tables and charts). Use a short search query.")]

    if web is not None:
        def search_web(query: str) -> ToolResult:
            try:
                pages = web.search(query, web_results)
            except WebSearchError as error:
                return f"Error: the web search failed ({error}).", []
            return as_text(pages), pages

        tools.append(StructuredTool.from_function(
            search_web, response_format="content_and_artifact",
            description="Search the public web: news, prices, other companies, public facts. "
                        "Never for the company's own rules."))

    if database is not None:
        def query_database(sql: str) -> ToolResult:
            try:
                result = database.run(sql)
            except (UnsafeQuery, sqlite3.Error) as error:
                return f"Error: {error}. Fix the query and call the tool again.", []
            document = database.document(sql, result)
            return document.page_content, [document]

        tools.append(StructuredTool.from_function(
            query_database, response_format="content_and_artifact",
            description="Run ONE read-only SQLite SELECT on the company database: people, "
                        "departments, headcounts, start dates, office holidays, expense "
                        "claims and budgets. Use the listed values exactly; match names with "
                        "LIKE (case-insensitive). The schema:\n\n" + database.schema()))
    return tools


ToolFactory = Callable[[Filters | None], list[BaseTool]]
