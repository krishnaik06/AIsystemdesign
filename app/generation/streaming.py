"""
Stream the answer while it is being written, instead of waiting for all of it.

graph.stream(..., stream_mode=["updates", "messages", "values"]) gives three kinds of events:

    ("updates",  {"retrieve": {...}})        a node finished: what it returned
    ("messages", (token_chunk, metadata))    a few characters from an LLM call
    ("values",   {...the whole state...})    the state after each step: the last one is
                                             the final result (Section 9: with the lists
                                             that reducers append to, like "actions")

Every LLM call streams tokens (the router, the reranker...), so we keep only those from
the nodes that write the reply: "chat" (plain text) and "generate" (RagAnswer JSON).
JSON arrives as '{"answerable": true, "answer": "You get 2' so partial_answer() pulls
out the answer text written so far.

The CLI and the API (POST /chat/stream, which the Streamlit app reads) both use
stream_graph(): one implementation, every screen.
"""

from collections.abc import Callable, Iterator
from typing import Any, Literal, NamedTuple

from langchain_core.utils.json import parse_partial_json

REPLY_NODES = {"chat", "generate"}  # the nodes whose tokens the user should see


class Event(NamedTuple):
    kind: Literal["step", "text", "done"]
    node: str = ""  # step / text: which node
    data: Any = None  # step: the node's update · text: the reply so far · done: final state


def partial_answer(raw: str) -> str:
    """The reply text so far, from a plain-text reply or RagAnswer JSON still arriving."""
    text = raw.strip()
    if text.startswith("```"):  # some models wrap JSON in a ```json fence
        text = text.split("\n", 1)[1] if "\n" in text else ""
    if not text.startswith("{"):
        return raw  # plain text: show it as it is
    try:
        data = parse_partial_json(text)
    except ValueError:
        return ""
    answer = data.get("answer") if isinstance(data, dict) else None
    return answer if isinstance(answer, str) else ""  # "" until "answer" starts arriving


def stream_graph(graph, state: dict, preview: Callable[[str], str] | None = None,
                 config: dict | None = None) -> Iterator[Event]:
    """Run the graph once, yielding steps and the growing reply, then the final state.

    Section 14: tokens reach the screen BEFORE the output guard sees the whole answer, and
    a streamed token can't be taken back. `preview` (the output guard's clean()) runs on the
    text so far, so a secret is redacted in the preview too. The final answer, from
    guard_output, is the one that counts: clients show it in place of the preview.

    Section 15: `config` goes to the graph: {"callbacks": [UsageTracker()]} measures it."""
    result, raw, shown = dict(state), {}, ""
    for mode, payload in graph.stream(state, config,
                                  stream_mode=["updates", "messages", "values"]):
        if mode == "values":
            result = payload  # LangGraph merged every update (reducers included) for us
        elif mode == "updates":
            for node, update in payload.items():
                yield Event("step", node, update or {})
        else:
            chunk, metadata = payload
            node = metadata.get("langgraph_node", "")
            if node in REPLY_NODES and chunk.text:
                raw[node] = raw.get(node, "") + chunk.text
                text = partial_answer(raw[node])
                if preview is not None:
                    text = preview(text)
                if text and text != shown:  # skip JSON keys and punctuation: no new words
                    shown = text
                    yield Event("text", node, text)
    yield Event("done", data=result)
