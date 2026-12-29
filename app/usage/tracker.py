"""
Section 15: where the time and the money go, for ONE request.

A LangChain callback handler sees every step of the graph and every model call:

    on_chain_start / on_chain_end     a graph node started / finished → its latency
    on_chat_model_start / on_llm_end  a model call → its tokens (usage_metadata) and model

LangGraph tags each run with the node it belongs to (metadata["langgraph_node"]), so a
model call is charged to the step that made it: "generate: 1,850 tokens, $0.0004".

    tracker = UsageTracker()
    graph.invoke(state, config={"callbacks": [tracker]})
    usage = tracker.summary(prices)     # latency per step, tokens and cost per model

One tracker per request: it is cheap, and requests never mix their numbers.

What it can't see: embedding calls (no callbacks in LangChain; they cost ~1/10 of a cent
per thousand questions with text-embedding-3-small) and calls made by other libraries
with their own HTTP clients (NeMo's IORails engine, Section 14b).
"""

import threading
import time
from dataclasses import dataclass, field
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from app.usage.prices import Price, price_of


@dataclass
class Step:
    node: str
    ms: float


@dataclass
class Call:
    node: str  # the graph step that made it ("" outside a graph)
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0  # input tokens billed at the cached price (OpenAI prompt caching)
    ms: float = 0.0


@dataclass
class Usage:
    """One request's numbers: what the API returns, the ledger keeps, the CLI prints."""

    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    models: dict[str, float] = field(default_factory=dict)  # model → cost
    # model → {"input": n, "output": n, "cached": n} (Section 16: the metrics)
    tokens: dict[str, dict[str, int]] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)  # in the order they finished
    unpriced: list[str] = field(default_factory=list)  # models with no price: cost unknown

    def node_ms(self) -> dict[str, float]:
        """Total time per node (a node can run twice: retrieve after a retry)."""
        out: dict[str, float] = {}
        for step in self.steps:
            out[step.node] = out.get(step.node, 0.0) + step.ms
        return out

    def line(self) -> str:
        """⏱ 2.31 s · 3 calls · 2,140 tokens · $0.00041"""
        cost = f"${self.cost_usd:.5f}" + (" + unpriced" if self.unpriced else "")
        return (f"⏱ {self.latency_ms / 1000:.2f} s · {self.calls} model calls · "
                f"{self.input_tokens + self.output_tokens:,} tokens · {cost}")


class UsageTracker(BaseCallbackHandler):
    """Collects the steps and the model calls of one request. Thread-safe: LangGraph may
    run nodes, and the callbacks, from several threads."""

    raise_error = False  # a bug here must never break an answer

    def __init__(self):
        self.started = time.perf_counter()
        self.finished: float | None = None
        self.steps: list[Step] = []
        self.calls: list[Call] = []
        self._nodes: dict[UUID, tuple[str, float]] = {}  # a running node: name, start
        self._llms: dict[UUID, tuple[str, float]] = {}  # a running model call: node, start
        self._lock = threading.Lock()

    # ---- graph steps ----
    def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        # Every runnable INSIDE a node has the same metadata: keep only the node's own run
        if node and kwargs.get("name") == node:
            with self._lock:
                self._nodes[run_id] = (node, time.perf_counter())

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        with self._lock:
            started = self._nodes.pop(run_id, None)
            if started:
                self.steps.append(Step(started[0], (time.perf_counter() - started[1]) * 1000))
            self.finished = time.perf_counter()

    on_chain_error = on_chain_end  # a failed step took time too

    # ---- model calls ----
    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        with self._lock:
            self._llms[run_id] = ((metadata or {}).get("langgraph_node", ""), time.perf_counter())

    def on_llm_start(self, serialized, prompts, *, run_id, metadata=None, **kwargs):
        self.on_chat_model_start(serialized, prompts, run_id=run_id, metadata=metadata)

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self._lock:
            node, start = self._llms.pop(run_id, ("", time.perf_counter()))
        ms = (time.perf_counter() - start) * 1000
        for generation in (response.generations[0] if response.generations else []):
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None) or {}
            meta = getattr(message, "response_metadata", None) or {}
            model = meta.get("model_name") or (response.llm_output or {}).get("model_name", "")
            details = usage.get("input_token_details") or {}
            with self._lock:
                self.calls.append(Call(node, model or "unknown", usage.get("input_tokens", 0),
                                       usage.get("output_tokens", 0),
                                       details.get("cache_read", 0) or 0, ms))
            break  # one generation per call is all DocuMind asks for

    # ---- the result ----
    def summary(self, prices: dict[str, Price] | None = None) -> Usage:
        with self._lock:
            calls, steps = list(self.calls), list(self.steps)
            end = self.finished or time.perf_counter()
        usage = Usage(latency_ms=(end - self.started) * 1000, steps=steps, calls=len(calls))
        for call in calls:
            usage.input_tokens += call.input_tokens
            usage.output_tokens += call.output_tokens
            usage.cached_tokens += call.cached_tokens
            kinds = usage.tokens.setdefault(call.model, {"input": 0, "output": 0, "cached": 0})
            kinds["input"] += call.input_tokens
            kinds["output"] += call.output_tokens
            kinds["cached"] += call.cached_tokens
            price = price_of(call.model, prices)
            if price is None:
                if call.model not in usage.unpriced:
                    usage.unpriced.append(call.model)
                continue
            cost = price.cost(call.input_tokens, call.output_tokens, call.cached_tokens)
            usage.cost_usd += cost
            usage.models[call.model] = usage.models.get(call.model, 0.0) + cost
        return usage
