"""
Section 16: structured logs. One JSON object per line, with the ids that tie it together.

    LOG_FORMAT=text   INFO  documind.api  POST /chat 200 4821ms        (your terminal)
    LOG_FORMAT=json   {"time": "...", "severity": "INFO", "message": "POST /chat 200",
                       "request_id": "a1b2c3d4e5f6", "user": "northwind:alice",
                       "trace_id": "4bf92f...", "path": "/chat", "status": 200, "ms": 4821}

Why JSON: a log platform (Cloud Logging, Loki, Datadog) can then FILTER on fields:
"every request of northwind:alice yesterday", "every answer slower than 10 s", "every
log line of request a1b2c3d4e5f6", without parsing free text.

Who set request_id? The API middleware, once per request, in a contextvar. Every log line
written while that request runs (in any module, in any thread the request uses) gets it
for free: nobody passes ids around.

Fields are added with `extra`:   log.info("answer", extra={"route": "documents", "ms": 812})

Cloud Logging reads three of the names below specially: `severity` (the level),
`message`, and `logging.googleapis.com/trace` (projects/P/traces/T): the line then shows
up under its trace in Cloud Trace.
"""

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime

# The request being served (set by the API middleware). "-" outside a request.
request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
user_id: contextvars.ContextVar[str] = contextvars.ContextVar("user_id", default="-")

# Everything a LogRecord has anyway: not copied as an extra field.
STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {
    "message", "asctime", "color_message"}  # color_message: uvicorn's, with terminal colours


def current_trace() -> tuple[str, str]:
    """The OpenTelemetry trace and span ids of the current span ('' when there is none)."""
    try:
        from opentelemetry import trace
    except ImportError:  # pragma: no cover - a dependency, but logging must never break
        return "", ""
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return "", ""
    return f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"


class JsonFormatter(logging.Formatter):
    def __init__(self, gcp_project: str = ""):
        super().__init__()
        self.gcp_project = gcp_project

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id.get(),
            "user": user_id.get(),
        }
        trace_id, span_id = current_trace()
        if trace_id:
            data["trace_id"], data["span_id"] = trace_id, span_id
            if self.gcp_project:  # Cloud Logging: show this line under its trace
                data["logging.googleapis.com/trace"] = (
                    f"projects/{self.gcp_project}/traces/{trace_id}")
                data["logging.googleapis.com/spanId"] = span_id
        data |= {k: v for k, v in vars(record).items()
                 if k not in STANDARD and not k.startswith("_")}
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """One readable line; the request id when there is one."""

    def format(self, record: logging.LogRecord) -> str:
        rid = request_id.get()
        line = f"{record.levelname:5}  {record.name}  " + (f"[{rid}] " if rid != "-" else "")
        line += record.getMessage()
        extras = {k: v for k, v in vars(record).items()
                  if k not in STANDARD and not k.startswith("_")}
        if extras:
            line += "  " + " ".join(f"{k}={v}" for k, v in extras.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(settings) -> None:
    """LOG_FORMAT and LOG_LEVEL → the root logger. Called once, at startup."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(settings.google_cloud_project)
                         if settings.log_format == "json" else TextFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(settings.log_level.upper())
    # one line per HTTP call (httpx2, primp: the web search's clients, Section 9)
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "urllib3", "primp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # uvicorn's own access log repeats our request line, without the ids: off
    logging.getLogger("uvicorn.access").handlers[:] = []
    logging.getLogger("uvicorn.access").propagate = False


def content(text: str, settings) -> dict:
    """What a log line may say about a question or an answer: its length, and the text
    only with LOG_CONTENT=true. Logs are copied, kept and read by many people."""
    return {"chars": len(text), **({"text": text} if settings.log_content else {})}
