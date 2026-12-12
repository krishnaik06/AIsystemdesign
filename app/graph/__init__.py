"""
The chatbot's flow, built with LangGraph.

    state.py    what flows between the steps
    nodes.py    one function per step
    builder.py  wires the steps into a graph

v0.2 flow (Section 5):

    START → route ─┬─ "chat" ─────► chat ──────────────────────────────────────► END
                   └─ "documents" ─► transform → retrieve → rerank → generate ──► END

generate returns a structured, checked answer; both chat and generate stream tokens.
"""
