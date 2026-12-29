"""
Section 8: conversations kept on the server.

POST   /sessions          start a conversation → its id
GET    /sessions          the most recent conversations (for a "history" sidebar)
GET    /sessions/{id}     every message, plus what the LLM will see of them (memory)
DELETE /sessions/{id}     forget a conversation

Then chat with {"message": "...", "session_id": "<id>"}: the server loads the history,
answers, and saves the new turn. The client sends only the new message.

Section 11: each user sees only their own conversations. Someone else's id answers 404.
"""

from typing import Annotated

from fastapi import APIRouter, Query, Response

from app.api.deps import SessionServiceDep, UserDep
from app.api.schemas import ErrorResponse, NewSession, SessionDetail, SessionList, SessionOut

router = APIRouter(prefix="/sessions", tags=["sessions"])
NOT_FOUND = {404: {"model": ErrorResponse}}


@router.post("", response_model=SessionOut, status_code=201)
def create_session(service: SessionServiceDep, user: UserDep,
                   body: NewSession | None = None) -> SessionOut:
    """Start a conversation. 201 Created: send its id with each message."""
    return service.create(body.title if body else "", user)


@router.get("", response_model=SessionList)
def list_sessions(service: SessionServiceDep, user: UserDep,
                  limit: Annotated[int, Query(ge=1, le=100)] = 20) -> SessionList:
    """Your most recently used conversations first."""
    return service.list(limit, user)


@router.get("/{session_id}", response_model=SessionDetail, responses=NOT_FOUND)
def get_session(session_id: str, service: SessionServiceDep, user: UserDep) -> SessionDetail:
    """The whole conversation, and `memory`: the summary and window the next prompt gets."""
    return service.get(session_id, user)


@router.delete("/{session_id}", status_code=204, responses=NOT_FOUND)
def delete_session(session_id: str, service: SessionServiceDep, user: UserDep) -> Response:
    """Delete the conversation and everything stored with it."""
    service.delete(session_id, user)
    return Response(status_code=204)
