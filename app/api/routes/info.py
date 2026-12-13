"""
GET /info    what this server runs: settings, the allowed options, prompts, the graph

Section 7: the Streamlit UI builds its menus from this. It doesn't know which rerankers
exist or which prompt versions are on disk: it asks. Add a prompt version on the server
and it appears in the UI's menu, with no change to the UI.
"""

from fastapi import APIRouter

from app import __version__
from app.api.deps import ServicesDep
from app.api.schemas import ServerInfo
from app.api.services import server_info

router = APIRouter(tags=["info"])


@router.get("/info", response_model=ServerInfo)
def info(services: ServicesDep) -> ServerInfo:
    """The server's settings and choices. No secrets: keys are never included."""
    return server_info(services, __version__)
