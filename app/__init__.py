"""DocuMind: a RAG chatbot built step by step."""

import tomllib
from pathlib import Path

# The version written in pyproject.toml (shown by the API at /health and /docs).
__version__ = tomllib.loads(
    (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
)["project"]["version"]
