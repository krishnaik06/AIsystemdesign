"""
ORCHESTRATION=agent: the LLM decides the steps (the ReAct pattern).

    START → agent ─┬─ tool calls ──► tools ──► agent   (loop: Reason → Act → Observe)
                   ├─ found passages ────────► generate → END
                   └─ nothing to look up ────► END     (its reply is the answer)

agent  REASONS: reads the question and everything its tools returned so far, then either
       calls tools (ACT) or says it is DONE.
tools  runs the calls and appends the results (OBSERVE) to the scratchpad.

The workflow (builder.py) makes the same decisions in a fixed order that we wrote. Here
the model makes them: it can query the database AND search the documents for one
question, or try a second query. That flexibility costs LLM calls, time and
predictability; AGENT_MAX_STEPS bounds it.

The agent does not write the final answer: generate does, from everything the tools
found, so the answer is the same cited, checked RagAnswer as in the workflow.
"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph

from app.generation.generator import NO_ANSWER, recent
from app.generation.prompts import AGENT_SYSTEM
from app.graph.cache import add_cache
from app.graph.guards import add_guards
from app.graph.nodes import count, make_generate_node
from app.graph.state import ChatState
from app.tools.agent import ToolFactory

MAX_PASSAGES = 10  # passages gathered over every tool call, for the answer


def rounds(state: ChatState) -> int:
    """How many times the agent has spoken (each time = one round of tool calls, or DONE)."""
    return sum(isinstance(m, AIMessage) for m in state.get("scratchpad", []))


def describe(call: dict) -> str:
    """search_documents("leave carry over") — one line per tool call, for the actions log."""
    value = " ".join(str(next(iter(call["args"].values()), "")).split())
    return f'{call["name"]}("{value if len(value) <= 120 else value[:117] + "…"}")'


# Section 11: which route each tool belongs to (a user without the route loses the tool)
TOOL_ROUTE = {"search_documents": "documents", "search_web": "web",
              "query_database": "database"}


def usable(tool_list: list, routes: list[str] | None) -> list:
    """The tools this user may call: all of them, or those of their allowed routes."""
    if routes is None:
        return tool_list
    return [t for t in tool_list if TOOL_ROUTE.get(t.name, "documents") in routes]


def make_agent_node(llm: BaseChatModel, tools: ToolFactory, max_steps: int):
    every_tool = tools(None)
    model = llm.bind_tools(every_tool)  # the model sees each tool's name + description

    def agent(state: ChatState) -> dict:
        messages = [SystemMessage(AGENT_SYSTEM), *recent(state.get("history")),
                    HumanMessage(state["question"]), *state.get("scratchpad", [])]
        allowed = usable(every_tool, state.get("routes"))
        # A tool the user may not use is not even SHOWN to the model (and run_tools
        # refuses it anyway, if the model names it).
        chosen = model if len(allowed) == len(every_tool) else llm.bind_tools(allowed)
        reply = chosen.invoke(messages)
        update: dict = {"route": "agent", "scratchpad": [reply]}
        if reply.tool_calls and rounds(state) < max_steps:  # ACT: the tools node runs them
            update["actions"] = [f"agent → {describe(c)}" for c in reply.tool_calls]
            return update
        update["actions"] = ["agent → done" if not reply.tool_calls
                             else f"agent → stopped after {max_steps} rounds"]
        if not state.get("documents"):  # nothing found: the reply itself is the answer
            text = reply.text.strip() if not reply.tool_calls else ""
            answer = NO_ANSWER if text.upper() in ("", "DONE") else text
            update.update(answer=answer, answerable=answer != NO_ANSWER, citations=[],
                          documents=[])
        return update

    return agent


def make_pick_after_agent(max_steps: int):
    def pick_after_agent(state: ChatState) -> str:
        last = state["scratchpad"][-1]
        if last.tool_calls and rounds(state) <= max_steps:
            return "tools"
        return "generate" if state.get("documents") else END

    return pick_after_agent


def same(a: Document, b: Document) -> bool:
    return a.page_content == b.page_content and a.metadata.get("source") == b.metadata.get(
        "source")


def make_tools_node(tools: ToolFactory):
    def run_tools(state: ChatState) -> dict:
        """Run every tool call of the agent's last message; keep what they found."""
        by_name = {tool.name: tool
                    for tool in usable(tools(state.get("filters")), state.get("routes"))}
        documents, results, actions, update = list(state.get("documents", [])), [], [], {}
        for call in state["scratchpad"][-1].tool_calls:
            tool = by_name.get(call["name"])
            try:
                if tool is None:
                    raise ValueError(f"there is no tool named {call['name']}")
                message = tool.invoke({**call, "type": "tool_call"})  # → ToolMessage
            except Exception as error:  # bad arguments, a crash: tell the model, carry on
                message = ToolMessage(f"Error: {error}", tool_call_id=call["id"])
            found = message.artifact or []
            documents += [d for d in found if not any(same(d, kept) for kept in documents)]
            if call["name"] == "query_database" and found:
                update["sql"] = call["args"].get("sql", "")
            results.append(message)
            outcome = "error" if message.text.startswith("Error") else count(len(found), "passage")
            actions.append(f"{call['name']} → {outcome}")
        return {**update, "scratchpad": results, "documents": documents[:MAX_PASSAGES],
                "actions": actions}

    return run_tools


def build_agent_graph(llm: BaseChatModel, tools: ToolFactory, *, max_steps: int = 6,
                      prompt_version: str = "latest", input_guard=None, output_guard=None,
                      cache=None, cache_namespace: str = "", strong_llm=None,
                      context_budget: int = 0):
    graph = StateGraph(ChatState)
    graph.add_node("agent", make_agent_node(llm, tools, max_steps))
    graph.add_node("tools", make_tools_node(tools))
    graph.add_node("generate", make_generate_node(llm, prompt_version, strong_llm=strong_llm,
                                                  context_budget=context_budget))

    first, last = add_cache(graph, "agent", cache, cache_namespace)  # Section 15
    end = add_guards(graph, first, input_guard, output_guard, last)  # Section 14
    graph.add_conditional_edges("agent", make_pick_after_agent(max_steps),
                                {"tools": "tools", "generate": "generate", END: end})
    graph.add_edge("tools", "agent")
    graph.add_edge("generate", end)
    return graph.compile()
