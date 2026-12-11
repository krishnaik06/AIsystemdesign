"""
The chatbot's flow, built with LangGraph.

    state.py    what flows between the steps
    nodes.py    one function per step
    builder.py  wires the steps into a graph

v0.1 flow:

    START → route ─┬─ "chat" ─────► chat ─────────────────► END
                   └─ "documents" ─► retrieve → generate ──► END
"""
