"""
GET /health         "is the process alive?"   always 200, checks nothing else
GET /health/ready   "can it serve requests?"  200 ready, or 503 if the vector store or
                                              the session store (Section 8) fails

Two questions, two endpoints. A container platform (Docker, Kubernetes) restarts a
server whose /health fails, and stops sending traffic to one whose /health/ready fails.
If /health checked OpenAI, an OpenAI outage would make the platform restart every
server, over and over, for nothing.
"""

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app import __version__
from app.api.deps import DocumentServiceDep, ServicesDep, SessionServiceDep
from app.api.schemas import Health, Readiness

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=Health)
def health(services: ServicesDep) -> Health:
    # auth: so a client knows whether to ask for a key before anything else (Section 11)
    return Health(version=__version__, auth=services.settings.auth)


@router.get("/ready", response_model=Readiness, responses={503: {"model": Readiness}})
def ready(service: DocumentServiceDep, sessions: SessionServiceDep):
    # (A missing OpenAI key is caught earlier: the server refuses to start without one.)
    checks = {}
    try:
        service.count()  # cheap: counts chunks without reading them
        checks["vector_store"] = "ok"
    except Exception as exc:
        checks["vector_store"] = f"error: {type(exc).__name__}"
    try:
        sessions.memory.store.ping()  # e.g. Redis or Postgres is down
        checks["session_store"] = "ok"
    except Exception as exc:
        checks["session_store"] = f"error: {type(exc).__name__}"
    ok = all(value == "ok" for value in checks.values())
    body = Readiness(status="ready" if ok else "not ready", checks=checks)
    return body if ok else JSONResponse(body.model_dump(), status_code=503)
