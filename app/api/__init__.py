"""
Section 6: DocuMind as an HTTP API (FastAPI).

    client ──HTTP──► routes/ ──► services.py ──► graph + providers (Sections 1-5)
                     │            │
                     │            └─ ChatService, SessionService, DocumentService: the work
                     └─ chat.py, sessions.py, documents.py, health.py, info.py

    schemas.py   every request and response body (validated by Pydantic)
    deps.py      hands each route its service (dependency injection) + the API key check
    errors.py    every failure → {"error": {"code", "message", "request_id"}}
    main.py      create_app(): startup, middleware, routes

The CLI still calls the graph directly. Since Section 7 the Streamlit app calls this
API (ui/client.py), and imports nothing from app/. Section 8 adds /sessions: the server
keeps each conversation (app/memory/), so a client sends only the new message.
"""
