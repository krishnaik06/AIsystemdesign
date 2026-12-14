"""
Dependencies: what a route needs, handed to it by FastAPI.

    @router.post("/chat")
    def chat(body: ChatRequest, service: ChatService = Depends(get_chat_service)): ...

FastAPI calls get_chat_service() for each request and passes the result in. The route
doesn't know where the service came from, so a test can swap it:

    app.dependency_overrides[get_chat_service] = lambda: FakeChatService()

The services themselves are built ONCE when the server starts (main.py's lifespan) and
kept on app.state: building a graph or opening a database per request would be slow.
"""

import secrets
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import APIKeyHeader

from app.api.errors import ApiError
from app.api.services import ChatService, DocumentService, Services, SessionService


def get_services(request: Request) -> Services:
    return request.app.state.services


def get_chat_service(services: Annotated[Services, Depends(get_services)]) -> ChatService:
    return services.chat


def get_session_service(services: Annotated[Services, Depends(get_services)]) -> SessionService:
    return services.sessions


def get_document_service(
    services: Annotated[Services, Depends(get_services)],
) -> DocumentService:
    return services.documents


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)  # adds 🔒 to /docs


def require_api_key(
    services: Annotated[Services, Depends(get_services)],
    key: Annotated[str | None, Depends(api_key_header)],
) -> None:
    """If API_KEY is set in .env, every request must send it in the X-API-Key header.

    Every answer costs OpenAI tokens: an open endpoint on the internet is a bill anyone
    can run up. (Real user accounts and per-user limits come in later sections.)
    """
    expected = services.settings.api_key
    if expected is None:
        return  # no key configured: open, fine on your own machine
    # compare_digest takes the same time whatever the input: no timing hints to attackers
    if key is None or not secrets.compare_digest(key, expected.get_secret_value()):
        raise ApiError(401, "invalid_api_key", "Send a valid key in the X-API-Key header.")


ServicesDep = Annotated[Services, Depends(get_services)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
SessionServiceDep = Annotated[SessionService, Depends(get_session_service)]
