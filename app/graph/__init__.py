"""
The chatbot's flow, built with LangGraph.

    state.py    what flows between the steps
    nodes.py    one function per step
    builder.py  wires the steps into a graph: the workflow
    agent.py    or the agent: the LLM picks the steps (ORCHESTRATION=agent)

Section 9's workflow (every part switched on):

    START → route ─┬─ chat ──────► chat ──────────────────────────────────────► END
                   ├─ database ──► database ────────────────────────► generate ► END
                   ├─ web ───────► web_search ──────────────────────► generate
                   └─ documents ─► transform → retrieve → rerank → grade ┬► generate
                                                  ▲                      ├► retry → retrieve
                                                                         └► web_search

Section 9's agent:

    START → agent ─┬─ tool calls ──► tools ──► agent
                   ├─ found passages ────────► generate → END
                   └─ nothing to look up ────► END

generate returns a structured, checked answer from any source; chat and generate stream.
"""
