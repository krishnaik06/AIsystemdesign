"""
The UI's connection to the DocuMind API: every call the Streamlit app makes goes here.

    Streamlit app  ──HTTP──►  FastAPI (app/api)  ──►  graph · vector store · OpenAI
    (this folder)             uv run python -m app.cli serve

Section 7 keeps the UI THIN: it imports nothing from app/ (a test checks this). It only
knows the API's URL and the JSON it sends and gets back. So the UI and the API can run
on different machines, be deployed separately, and the API can change its internals
without the UI noticing.

Configured from the environment or .env:

    DOCUMIND_API_URL   where the API runs (default http://127.0.0.1:8000)
    DOCUMIND_API_KEY   sent as X-API-Key; if unset, API_KEY is used (same .env, same key)

Section 11 (AUTH=on): each person signs in with THEIR OWN key, in the page. The key is
traded for a token (POST /auth/token), and the token goes with every call of that
browser session only: client.as_user(token).
"""

import json
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

import httpx
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class UiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    api_url: str = Field("http://127.0.0.1:8000", validation_alias="DOCUMIND_API_URL")
    api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("DOCUMIND_API_KEY", "API_KEY"))


class ApiError(Exception):
    """A failed call, with the API's error code and message (or ours, if it never answered)."""

    def __init__(self, status: int | None, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class DocuMindClient:
    """One method per endpoint. Takes an httpx.Client, so tests can pass a FastAPI TestClient."""

    def __init__(self, http: httpx.Client, headers: dict[str, str] | None = None):
        self.http = http
        self.headers = headers or {}  # Section 11: this user's token, on every call

    def as_user(self, token: str) -> "DocuMindClient":
        """The same connection, signed in as one user (Section 11).

        A NEW client object, not a header set on this one: the Streamlit app caches ONE
        client for every browser tab (st.cache_resource). A token set on it would make
        every visitor that user."""
        return DocuMindClient(self.http, {"Authorization": f"Bearer {token}"})

    # ---- plumbing ----
    def _call(self, method: str, path: str, **kwargs) -> httpx.Response:
        try:
            headers = {**self.headers, **kwargs.pop("headers", {})}
            response = self.http.request(method, path, headers=headers, **kwargs)
        except httpx.TransportError as error:  # nothing listening, DNS, timeout...
            raise ApiError(None, "api_unreachable", str(error)) from error
        if response.is_error:
            raise error_from(response)
        return response

    # ---- endpoints ----
    def health(self) -> dict:
        """GET /health: open. Section 11: {"auth": "on"} means sign in first."""
        return self._call("GET", "/health").json()

    def token(self, api_key: str) -> dict:
        """POST /auth/token: your API key → {"access_token", "expires_in", "user"}."""
        return self._call("POST", "/auth/token", headers={"X-API-Key": api_key}).json()

    def me(self) -> dict:
        """GET /me: who this client is signed in as: tenant, role, groups."""
        return self._call("GET", "/me").json()

    def info(self) -> dict:
        """GET /info: settings, the allowed options, prompts, the graph's shape."""
        return self._call("GET", "/info").json()

    def documents(self) -> dict:
        """GET /documents: {"documents": [{"source", "chunks"}], "total_chunks"}."""
        return self._call("GET", "/documents").json()

    def clear(self) -> None:
        """DELETE /documents: empty the knowledge base."""
        self._call("DELETE", "/documents")

    def upload(self, files: list[tuple[str, bytes]], group: str = "everyone") -> dict:
        """POST /documents: answers at once with a job; ingestion runs in the background.
        Section 11: `group` = who in the tenant may read them."""
        parts = [("files", (name, content)) for name, content in files]
        return self._call("POST", "/documents", files=parts, data={"group": group}).json()

    def delete_document(self, source: str) -> None:
        """DELETE /documents/{source} (Section 17): one document's chunks."""
        self._call("DELETE", f"/documents/{quote(source, safe='')}")

    def reindex(self, everything: bool = False) -> dict | None:
        """POST /documents/reindex (Section 17): a job, or None if nothing was stale."""
        response = self._call("POST", "/documents/reindex", params={"everything": everything})
        return response.json() if response.status_code == 202 else None

    def job(self, job_id: str) -> dict:
        """GET /jobs/{id}: queued → running → done (or failed)."""
        return self._call("GET", f"/jobs/{job_id}").json()

    def image(self, name: str) -> bytes:
        """GET /images/{name}: a picture taken from a document (Section 10), as PNG bytes."""
        return self._call("GET", f"/images/{name}").content

    # ---- conversations (Section 8): kept by the server ----
    def create_session(self, title: str = "") -> dict:
        """POST /sessions: a new conversation → {"id", "title", ...}."""
        return self._call("POST", "/sessions", json={"title": title}).json()

    def sessions(self, limit: int = 20) -> list[dict]:
        """GET /sessions: the most recently used conversations first."""
        return self._call("GET", "/sessions", params={"limit": limit}).json()["sessions"]

    def session(self, session_id: str) -> dict:
        """GET /sessions/{id}: every message, and `memory`: what the LLM will see."""
        return self._call("GET", f"/sessions/{session_id}").json()

    def delete_session(self, session_id: str) -> None:
        self._call("DELETE", f"/sessions/{session_id}")

    def feedback(self, request_id: str, score: str, comment: str = "") -> dict:
        """POST /feedback (Section 16): "up" or "down" on one answer (its request_id)."""
        return self._call("POST", "/feedback", json={"request_id": request_id, "score": score,
                                                     "comment": comment}).json()

    def chat_stream(self, body: dict) -> Iterator[tuple[str, dict]]:
        """POST /chat/stream: yield (event, data) as each Server-Sent Event arrives."""
        try:
            with self.http.stream("POST", "/chat/stream", json=body,
                                  headers=self.headers) as response:
                if response.is_error:  # e.g. 422 for a bad option: sent before any event
                    response.read()
                    raise error_from(response)
                yield from read_events(response.iter_lines())
        except httpx.TransportError as error:
            raise ApiError(None, "api_unreachable", str(error)) from error


def read_events(lines: Iterator[str]) -> Iterator[tuple[str, dict]]:
    """Parse Server-Sent Events: "event: x" and "data: {...}" lines, then an empty line."""
    event, data = "message", []
    for line in lines:
        if line.startswith("event:"):
            event = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data.append(line[len("data:"):].strip())
        elif not line and data:  # an empty line ends one event
            yield event, json.loads("\n".join(data))
            event, data = "message", []
    if data:  # the stream ended without a final empty line
        yield event, json.loads("\n".join(data))


def error_from(response: httpx.Response) -> ApiError:
    """The API's error shape → ApiError. Anything else (a proxy's HTML page) → a summary."""
    try:
        error = response.json()["error"]
        return ApiError(response.status_code, error["code"], error["message"])
    except (ValueError, KeyError, TypeError):
        return ApiError(response.status_code, "http_error",
                        f"HTTP {response.status_code} from the API.")


def connect(settings: UiSettings | None = None) -> DocuMindClient:
    """A client for the API in DOCUMIND_API_URL. (Tests replace this function.)"""
    settings = settings or UiSettings()
    headers = {"X-API-Key": settings.api_key.get_secret_value()} if settings.api_key else {}
    # Answers can take a while (reranking, long documents): wait up to 2 minutes between
    # two pieces of data, but give up quickly if nothing is listening at all.
    timeout = httpx.Timeout(120, connect=3)
    return DocuMindClient(httpx.Client(base_url=settings.api_url, headers=headers,
                                       timeout=timeout))
