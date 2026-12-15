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
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.api.errors import ApiError
from app.api.services import ChatService, DocumentService, Services, SessionService
from app.auth import InvalidToken, User, read_token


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
bearer = HTTPBearer(auto_error=False)  # Authorization: Bearer <token>  (Section 11)


def require_api_key(
    services: Annotated[Services, Depends(get_services)],
    key: Annotated[str | None, Depends(api_key_header)],
) -> None:
    """AUTH=off: if API_KEY is set in .env, every request must send it in X-API-Key.

    Every answer costs OpenAI tokens: an open endpoint on the internet is a bill anyone
    can run up. One shared key says "someone we trust", not WHO: Section 11's AUTH=on
    gives every user their own key.
    """
    expected = services.settings.api_key
    if expected is None:
        return  # no key configured: open, fine on your own machine
    # compare_digest takes the same time whatever the input: no timing hints to attackers
    if key is None or not secrets.compare_digest(key, expected.get_secret_value()):
        raise ApiError(401, "invalid_api_key", "Send a valid key in the X-API-Key header.")


def current_user(
    request: Request,
    services: Annotated[Services, Depends(get_services)],
    key: Annotated[str | None, Depends(api_key_header)],
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> User | None:
    """Section 11: WHO is asking. None when AUTH=off (one company, no accounts).

    AUTH=on: a token (Authorization: Bearer ...) or the user's own API key (X-API-Key).
    FastAPI runs this once per request, however many routes and dependencies ask for it.
    """
    settings = services.settings
    if settings.auth == "off":
        require_api_key(services, key)
        return None
    if credentials is not None:
        try:
            user = read_token(credentials.credentials, settings.jwt_secret.get_secret_value())
        except InvalidToken as error:
            raise ApiError(401, "invalid_token", f"{error}. POST /auth/token for a new one.") \
                from None
    elif key is not None:
        user = services.users.user_for_key(key)
        if user is None:  # the same answer for "no such key" and "revoked": no hints
            raise ApiError(401, "invalid_api_key", "This API key is not valid.")
    else:
        raise ApiError(401, "not_authenticated",
                       "Sign in: send your API key (X-API-Key) or a token (Bearer).")
    request.state.user = user.id  # for the log line (main.py)
    return user


ServicesDep = Annotated[Services, Depends(get_services)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
SessionServiceDep = Annotated[SessionService, Depends(get_session_service)]
UserDep = Annotated[User | None, Depends(current_user)]  # Section 11
