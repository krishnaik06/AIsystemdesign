"""
Section 14: the guards, as two nodes around the graph (the workflow and the agent alike).

    START → guard_input ─┬─ blocked ─────────────────────────────────────────► END
                         └─ allowed ─► route → … → generate / chat ─► guard_output → END

Putting them IN the graph, not in the API, means every client gets them: the API, the
Streamlit UI, the CLI and the evaluation runner all call the graph.
Both are optional: build_graph() without guards is Section 13's graph exactly.
"""

from langgraph.graph import END, START, StateGraph

from app.graph.state import ChatState
from app.guardrails import InputGuard, OutputGuard


def make_input_guard_node(guard: InputGuard):
    def guard_input(state: ChatState) -> dict:
        result = guard.check(state["question"])
        if not result.blocked:
            return {"guard": {"blocked": None, "by": result.by}}
        return {
            "answer": result.reply, "answerable": False, "citations": [], "documents": [],
            "route": "blocked",
            "guard": {"blocked": result.blocked, "reason": result.reason, "by": result.by},
            "actions": [f"guard → blocked: {result.blocked} ({result.by}: {result.reason})"],
        }

    return guard_input


def make_output_guard_node(guard: OutputGuard):
    def guard_output(state: ChatState) -> dict:
        return guard.check(state)

    return guard_output


def add_guards(graph: StateGraph, first: str, input_guard: InputGuard | None,
               output_guard: OutputGuard | None, last: str = END) -> str:
    """Connect START to `first` (through the input guard, if any). Returns the node the
    answering nodes should go to: "guard_output", or `last` when there is no output guard.
    (`last`: where the output guard goes. Section 15: the cache_store node.)"""
    if input_guard is None:
        graph.add_edge(START, first)
    else:
        graph.add_node("guard_input", make_input_guard_node(input_guard))
        graph.add_edge(START, "guard_input")
        graph.add_conditional_edges(
            "guard_input",
            lambda state: END if state.get("route") == "blocked" else first,
            [first, END])
    if output_guard is None:
        return last
    graph.add_node("guard_output", make_output_guard_node(output_guard))
    graph.add_edge("guard_output", last)
    return "guard_output"
