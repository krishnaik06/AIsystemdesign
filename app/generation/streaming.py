"""
Stream the answer while it is being written, instead of waiting for all of it.

graph.stream(..., stream_mode=["updates", "messages"]) gives two kinds of events:

    ("updates",  {"retrieve": {...}})        a node finished: what it returned
    ("messages", (token_chunk, metadata))    a few characters from an LLM call

Every LLM call streams tokens (the router, the reranker...), so we keep only those from
the nodes that write the reply: "chat" (plain text) and "generate" (RagAnswer JSON).
JSON arrives as '{"answerable": true, "answer": "You get 2' so partial_answer() pulls
out the answer text written so far.

The CLI and the API (POST /chat/stream, which the Streamlit app reads) both use
stream_graph(): one implementation, every screen.
"""

from collections.abc import Iterator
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


def stream_graph(graph, state: dict) -> Iterator[Event]:
    """Run the graph once, yielding steps and the growing reply, then the final state."""
    result, raw, shown = dict(state), {}, ""
    for mode, payload in graph.stream(state, stream_mode=["updates", "messages"]):
        if mode == "updates":
            for node, update in payload.items():
                result.update(update or {})
                yield Event("step", node, update or {})
        else:
            chunk, metadata = payload
            node = metadata.get("langgraph_node", "")
            if node in REPLY_NODES and chunk.text:
                raw[node] = raw.get(node, "") + chunk.text
                text = partial_answer(raw[node])
                if text and text != shown:  # skip JSON keys and punctuation: no new words
                    shown = text
                    yield Event("text", node, text)
    yield Event("done", data=result)
