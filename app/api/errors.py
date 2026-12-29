"""
Errors: every failure becomes ONE JSON shape, with the right HTTP status.

    {"error": {"code": "unsupported_file_type", "message": "...", "request_id": "..."}}

`code` is for programs (stable, never reworded); `message` is for people.
`request_id` matches the X-Request-ID header and the server log line, so a user's
bug report leads straight to the log.

| Where it fails                       | Status | code                       |
|--------------------------------------|--------|----------------------------|
| bad request body (schemas.py)        | 422    | invalid_request            |
| our own checks (ApiError)            | 4xx    | e.g. unsupported_file_type |
| unknown session (Section 8)          | 404    | session_not_found          |
| no key or token, or a bad one (S. 11)| 401    | not_authenticated, ...     |
| not allowed: role, scope (Section 11)| 403    | forbidden                  |
| OpenAI: rate limit                   | 429    | llm_rate_limited           |
| OpenAI: wrong or missing key         | 502    | llm_auth_failed            |
| OpenAI: down or too slow             | 503    | llm_unavailable            |
| anything else (a bug)                | 500    | internal_error             |

The last row never shows the exception text: it could contain paths, keys or data.
The details go to the server log instead.
"""

import logging

import openai
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from app.auth.access import AccessDenied

log = logging.getLogger("documind.api")


class ApiError(Exception):
    """Raise this from a route or a service to answer with a clean error."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def to_api_error(exc: Exception) -> ApiError:
    """Turn any exception into an ApiError: known ones get a precise answer."""
    if isinstance(exc, ApiError):
        return exc
    if isinstance(exc, AccessDenied):  # Section 11: who may do what
        return ApiError(403, "forbidden", str(exc))
    # (A search refused for a missing scope, PermissionError, is OUR bug: a 500 below.)
    if isinstance(exc, openai.RateLimitError):
        return ApiError(429, "llm_rate_limited", "The language model is busy. Retry shortly.")
    if isinstance(exc, openai.AuthenticationError):
        return ApiError(502, "llm_auth_failed", "The server's OpenAI key was rejected.")
    if isinstance(exc, openai.APIConnectionError | openai.InternalServerError):
        return ApiError(503, "llm_unavailable", "The language model can't be reached.")
    return ApiError(500, "internal_error", "Something went wrong on our side.")


def count_error(request: Request, code: str) -> None:
    """Section 16: documind_errors_total{code}, for the error-rate alert."""
    services = getattr(request.app.state, "services", None)
    observer = getattr(services, "observer", None)
    if observer is not None and observer.metrics is not None:
        observer.metrics.errors.labels(code).inc()


def error_body(error: ApiError, request: Request, details: list | None = None) -> dict:
    body = {"code": error.code, "message": error.message,
            "request_id": getattr(request.state, "request_id", None)}
    if details is not None:
        body["details"] = details
    return {"error": body}


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        error = ApiError(422, "invalid_request", "The request is not valid. See details.")
        # jsonable_encoder: the error list can hold values JSON can't encode as they are
        details = jsonable_encoder(exc.errors(), exclude={"ctx", "url"})
        count_error(request, error.code)
        return JSONResponse(error_body(error, request, details), status_code=422)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        # FastAPI's own errors (404 unknown URL, 405 wrong method...), in our shape
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        error = ApiError(exc.status_code, code, str(exc.detail))
        count_error(request, code)
        return JSONResponse(error_body(error, request), status_code=exc.status_code,
                            headers=exc.headers)

    async def known_or_unknown(request: Request, exc: Exception):
        error = to_api_error(exc)
        count_error(request, error.code)
        if error.status >= 500:
            log.error("request %s failed", getattr(request.state, "request_id", "?"),
                      exc_info=exc)
        return JSONResponse(error_body(error, request), status_code=error.status)

    app.add_exception_handler(ApiError, known_or_unknown)
    app.add_exception_handler(AccessDenied, known_or_unknown)
    app.add_exception_handler(openai.OpenAIError, known_or_unknown)
    app.add_exception_handler(Exception, known_or_unknown)  # the safety net: bugs
