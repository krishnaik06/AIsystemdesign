"""
The question-answering flow, built with LangGraph.

    state.py    what flows between the steps
    nodes.py    one function per step
    builder.py  wires the steps into a graph

v0.1 flow:   START → retrieve → generate → END
"""
