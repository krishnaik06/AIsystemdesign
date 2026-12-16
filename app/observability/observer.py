"""
Section 16: everything that watches an answer, in one object the services are handed.

    observer.run(tracker, request_id=..., ...)   the graph's config: callbacks + labels
    observer.answered(...)                       one "answer" log line, the metrics,
                                                 and the answer kept for feedback
    observer.graded(answer, score, comment)      a 👍/👎: counted, and sent to LangSmith

Observability.off() does nothing at all: what the tests (and the CLI) use by default.
"""

import logging
import uuid

from app.observability import logs
from app.observability.feedback import Answer, FeedbackStore
from app.observability.metrics import Metrics
from app.observability.tracing import (
    TRACER_NAME,
    OtelCallback,
    langsmith_client,
    langsmith_tracer,
    make_tracer_provider,
    run_config,
)

log = logging.getLogger("documind.answers")


def new_request_id() -> str:
    """The id of the request being served (set by the API middleware), or a new one."""
    rid = logs.request_id.get()
    return rid if rid != "-" else uuid.uuid4().hex[:12]


class Observability:
    def __init__(self, settings=None, *, metrics: Metrics | None = None,
                 feedback: FeedbackStore | None = None, tracer_provider=None,
                 langsmith=None):
        self.settings = settings
        self.metrics, self.feedback, self.langsmith = metrics, feedback, langsmith
        self.tracer_provider = tracer_provider
        self.tracer = tracer_provider.get_tracer(TRACER_NAME) if tracer_provider else None

    @classmethod
    def off(cls) -> "Observability":
        return cls()

    @classmethod
    def from_settings(cls, settings, exporter=None) -> "Observability":
        """METRICS, TRACING, FEEDBACK_DB → the real thing. `exporter`: tests' span sink."""
        feedback = FeedbackStore.from_settings(settings)
        pruned = feedback.prune()  # answers nobody graded, older than FEEDBACK_KEEP_DAYS
        if pruned:
            log.info("feedback: deleted %d old answers", pruned)
        provider = (make_tracer_provider(settings, exporter)
                    if settings.tracing in ("otel", "both") else None)
        return cls(settings, metrics=Metrics() if settings.metrics else None,
                   feedback=feedback, tracer_provider=provider,
                   langsmith=langsmith_client(settings))

    @property
    def log_content(self) -> bool:
        return bool(self.settings and self.settings.log_content)

    def run(self, tracker, *, request_id: str, user_id: str = "",
            session_id: str = "") -> dict:
        """The config for one graph run: the usage tracker (Section 15), the tracers."""
        callbacks = [tracker]
        if self.tracer is not None:
            callbacks.append(OtelCallback(self.tracer, request_id=request_id,
                                          log_content=self.log_content))
        if self.langsmith is not None:
            callbacks.append(langsmith_tracer(self.langsmith, self.settings))
        return run_config(callbacks, request_id=request_id, user_id=user_id,
                          session_id=session_id)

    def answered(self, *, question: str, response, usage, config: dict,
                 user_id: str = "", tenant: str = "") -> None:
        """One answer is done: log it, count it, keep it for feedback."""
        if self.metrics is not None:
            self.metrics.observe_answer(response, usage)
        fields = {"route": response.route, "cache": response.cached or "miss",
                  "model": response.model or "-", "answerable": response.answerable,
                  "sources": len(response.sources)}
        if usage is not None:
            fields |= {"ms": round(usage.latency_ms), "input_tokens": usage.input_tokens,
                       "output_tokens": usage.output_tokens,
                       "cost_usd": round(usage.cost_usd, 6)}
        if response.blocked:
            fields["blocked"] = response.blocked
        if response.warnings:
            fields["warnings"] = len(response.warnings)
        fields["question"] = logs.content(question, self.settings) if self.settings else {
            "chars": len(question)}
        log.info("answer", extra=fields)
        if self.feedback is not None:
            cited = {s.source for s in response.sources}
            self.feedback.remember(request_id=response.request_id, run_id=str(config["run_id"]),
                                   user_id=user_id, tenant=tenant, question=question,
                                   answer=response.answer, route=response.route,
                                   model=response.model or "", sources=",".join(sorted(cited)))

    def graded(self, answer: Answer, score: int, comment: str = "") -> bool:
        """A 👍 (1) or 👎 (0) on one answer. True if it was also sent to LangSmith."""
        self.feedback.add(answer.request_id, score, comment)
        if self.metrics is not None:
            self.metrics.feedback.labels("up" if score else "down").inc()
        log.info("feedback", extra={"answer_of": answer.request_id,
                                    "score": "up" if score else "down",
                                    "comment_chars": len(comment)})
        if self.langsmith is None:
            return False
        try:  # the feedback is saved already: LangSmith being down mustn't lose it
            self.langsmith.create_feedback(answer.run_id, key="user_score", score=score,
                                           comment=comment or None)
            return True
        except Exception:
            log.warning("feedback: LangSmith refused it", exc_info=True)
            return False

    def shutdown(self) -> None:
        """Send what is still buffered (spans, LangSmith runs) before the server exits."""
        if self.tracer_provider is not None:
            self.tracer_provider.shutdown()
        if self.langsmith is not None and hasattr(self.langsmith, "flush"):
            self.langsmith.flush()
