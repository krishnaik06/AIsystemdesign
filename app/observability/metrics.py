"""
Section 16: metrics. Numbers over time, cheap to keep, the thing alerts and dashboards use.

GET /metrics answers in Prometheus' text format. Prometheus scrapes it every 15 s and
keeps the history; Grafana draws it (docker compose up -d prometheus grafana).

    counter     only goes up: requests, tokens, dollars, errors. Graph its rate()
    histogram   counts values in buckets: latency. Gives p50 / p95 / p99 with
                histogram_quantile(0.95, rate(documind_request_seconds_bucket[5m]))

LABELS split a metric: documind_requests_total{route="/chat", status="200"}. Every
combination of label values is its own time series, so a label must have FEW values:
the route TEMPLATE ("/sessions/{session_id}"), never the real path with an id in it, and
never a user id (10,000 users × every metric = a very slow, very expensive Prometheus).
Per user is the ledger's job (Section 15).
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    disable_created_metrics,
    generate_latest,
)

# Without this, every counter has a twin "..._created" series (when it started): noise here
disable_created_metrics()

# Seconds. Answers take 1-15 s, so the buckets go well past the usual web defaults.
REQUEST_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60)
NODE_BUCKETS = (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 10)


class Metrics:
    """Every DocuMind metric, in one registry (one per app: tests build their own)."""

    def __init__(self):
        self.registry = r = CollectorRegistry()
        self.requests = Counter("documind_requests_total", "HTTP requests",
                                ["method", "route", "status"], registry=r)
        self.request_seconds = Histogram("documind_request_seconds", "HTTP request latency "
                                         "(streams: until the first byte)", ["route"],
                                         buckets=REQUEST_BUCKETS, registry=r)
        self.answers = Counter("documind_answers_total", "Answers given",
                               ["route", "cache", "model"], registry=r)
        self.answer_seconds = Histogram("documind_answer_seconds", "Whole graph, per answer",
                                        ["cache"], buckets=REQUEST_BUCKETS, registry=r)
        self.node_seconds = Histogram("documind_node_seconds", "Time per graph node",
                                      ["node"], buckets=NODE_BUCKETS, registry=r)
        self.tokens = Counter("documind_llm_tokens_total", "Model tokens",
                              ["model", "kind"], registry=r)  # kind: input, output, cached
        self.cost = Counter("documind_llm_cost_usd_total", "Model cost in USD", ["model"],
                            registry=r)
        self.blocked = Counter("documind_blocked_total", "Questions refused by the input "
                               "guard", ["reason"], registry=r)
        self.warnings = Counter("documind_output_warnings_total", "Answers changed or flagged "
                                "by the output guard", registry=r)
        self.errors = Counter("documind_errors_total", "Failed requests", ["code"], registry=r)
        self.feedback = Counter("documind_feedback_total", "User feedback", ["score"],
                                registry=r)  # score: up, down

    def observe_answer(self, response, usage) -> None:
        """One answer: ChatResponse + Usage (Section 15's tracker)."""
        cache = response.cached or "miss"
        self.answers.labels(response.route, cache, response.model or "-").inc()
        if response.blocked:
            self.blocked.labels(response.blocked).inc()
        if response.warnings:
            self.warnings.inc()
        if usage is None:
            return
        self.answer_seconds.labels(cache).observe(usage.latency_ms / 1000)
        for step in usage.steps:
            self.node_seconds.labels(step.node).observe(step.ms / 1000)
        for model, cost in usage.models.items():
            self.cost.labels(model).inc(cost)
        for model, kinds in usage.tokens.items():
            for kind, n in kinds.items():
                if n:
                    self.tokens.labels(model, kind).inc(n)

    def export(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
