"""
Section 11: signing in.

POST /auth/token   your API key (X-API-Key) → a token for the next JWT_MINUTES
GET  /me           who you are: tenant, role, groups (the UI shows it)

Why trade a key for a token? The key is long-lived: send it as rarely as possible. The
token is short-lived, carries who you are (tenant, role, groups), and any server can check
it with JWT_SECRET alone, without a database lookup. The UI signs in once with the key,
then sends only the token.

    curl -X POST localhost:8000/auth/token -H "X-API-Key: dm_..."
    curl localhost:8000/me -H "Authorization: Bearer eyJhbGciOi..."
"""

from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import ServicesDep, UserDep, api_key_header
from app.api.errors import ApiError
from app.api.schemas import ErrorResponse, TokenOut, UserOut
from app.api.services import user_out
from app.auth import issue_token

router = APIRouter(tags=["auth"])


@router.post("/auth/token", response_model=TokenOut,
             responses={400: {"model": ErrorResponse}, 401: {"model": ErrorResponse}})
def token(services: ServicesDep,
          key: Annotated[str | None, Depends(api_key_header)]) -> TokenOut:
    """Trade your API key for a short-lived token. Open: the key IS the sign-in."""
    settings = services.settings
    if settings.auth == "off":
        raise ApiError(400, "auth_off", "AUTH=off: there are no users, so no tokens.")
    user = services.users.user_for_key(key) if key else None
    if user is None:
        raise ApiError(401, "invalid_api_key", "Send your API key in the X-API-Key header.")
    access_token, seconds = issue_token(user, settings.jwt_secret.get_secret_value(),
                                        settings.jwt_minutes)
    return TokenOut(access_token=access_token, expires_in=seconds,
                    user=user_out(user, settings))


@router.get("/me", response_model=UserOut, responses={401: {"model": ErrorResponse}})
def me(services: ServicesDep, user: UserDep) -> UserOut:
    """Who you are signed in as, and what you may read."""
    return user_out(user, services.settings)
