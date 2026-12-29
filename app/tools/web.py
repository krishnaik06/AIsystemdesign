"""
Web search: pages from the public web, as Documents.

| WEB_SEARCH  | Needs                 | Notes                                             |
|-------------|-----------------------|---------------------------------------------------|
| off         | -                     | no web route, no fallback                         |
| duckduckgo  | nothing (the default) | free; rate-limited if you send many queries       |
| tavily      | TAVILY_API_KEY        | built for LLM apps: cleaner page extracts; free tier |

Same pattern as the vector stores and session stores: one small interface (search), a
factory that picks the backend, and the rest of the app never knows which one runs.

A web search SENDS THE QUESTION to another company. For a company chatbot that matters:
"Is our merger with X going ahead?" should not leave the building. WEB_SEARCH=off if
your questions must stay inside.
"""

from typing import Protocol

import httpx
from langchain_core.documents import Document

from app.config import Settings
from app.guardrails.documents import screen_chunks


class WebSearchError(RuntimeError):
    """The search failed (network, rate limit, bad key). The graph carries on without it."""


class WebSearch(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Document]: ...


def web_document(title: str, url: str, text: str) -> Document:
    """One result → one passage. The URL is the source, so citations point at the page.

    Section 14: a web page is written by anyone, so it is screened like an uploaded
    document (hidden characters out, instructions flagged). It is never ingested, so this
    is the only place to do it. Flagged, not dropped: the passage stays, with a warning."""
    page = Document(page_content=f"{title}\n{text}".strip(),
                    metadata={"source": url, "section": title, "origin": "web",
                              "file_type": "web"})
    return screen_chunks([page], "flag")[0]


class DuckDuckGoSearch:
    name = "duckduckgo"

    def search(self, query: str, k: int) -> list[Document]:
        from ddgs import DDGS  # imported here: only needed when this backend runs
        from ddgs.exceptions import DDGSException

        try:
            results = DDGS().text(query, max_results=k)
        except DDGSException as error:
            raise WebSearchError(f"DuckDuckGo: {error}") from error
        return [web_document(r.get("title", ""), r.get("href", ""), r.get("body", ""))
                for r in results[:k]]


class TavilySearch:
    name = "tavily"
    URL = "https://api.tavily.com/search"

    def __init__(self, api_key: str, client: httpx.Client | None = None):
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=15)  # tests pass a fake transport

    def search(self, query: str, k: int) -> list[Document]:
        try:
            response = self.client.post(
                self.URL, headers={"Authorization": f"Bearer {self.api_key}"},
                json={"query": query, "max_results": k, "search_depth": "basic"})
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise WebSearchError(f"Tavily: {error}") from error
        return [web_document(r.get("title", ""), r.get("url", ""), r.get("content", ""))
                for r in response.json().get("results", [])[:k]]


def get_web_search(settings: Settings) -> WebSearch | None:
    """WEB_SEARCH → a backend, or None when it is off."""
    if settings.web_search == "duckduckgo":
        return DuckDuckGoSearch()
    if settings.web_search == "tavily":
        return TavilySearch(settings.tavily_api_key.get_secret_value())
    return None
