"""Your first LangGraph: the Phase 3 shape, with plain Python instead of LLMs.

CONCEPTS
- STATE: one shared dict (a TypedDict) that every node can read.
- NODE: a normal function  state -> dict of updates.  It returns ONLY the
  keys it changed; LangGraph merges them into the state.
- REDUCER: how an update is merged. Default = replace the old value.
  Annotated[list, operator.add] = APPEND to the list instead.
- EDGE: "after node A, go to node B" (fixed).
- CONDITIONAL EDGE: a function reads the state and returns the NAME of the
  next node. This is how a supervisor routes, and how loops happen.
- START / END: the graph's entry and exit.
- compile(): checks the wiring and gives a runnable (invoke / stream).

No LLM here on purpose: first see how the graph moves, then (from Step 3.2)
replace the if/else in supervisor() with an LLM decision.
"""

import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

MAX_STEPS = 6  # loop guard: the graph stops even if the supervisor never says "finish"


class State(TypedDict):
    task: str
    research: Annotated[list[str], operator.add]  # reducer: new items are appended
    draft: str  # no reducer: a new value replaces the old one
    next: str
    steps: Annotated[int, operator.add]  # each node adds 1


# ---- nodes: read the state, return only what changed ------------------------


def supervisor(state: State) -> dict:
    """Decides who works next. Step 3.2 replaces these if/else rules with an LLM."""
    if not state["research"]:
        decision = "researcher"
    elif not state["draft"]:
        decision = "writer"
    else:
        decision = "finish"
    print(f"  supervisor: research={len(state['research'])} draft={bool(state['draft'])} -> {decision}")
    return {"next": decision, "steps": 1}


def researcher(state: State) -> dict:
    facts = [f"fact about {state['task']} #1", f"fact about {state['task']} #2"]  # pretend RAG
    print(f"  researcher: found {len(facts)} facts")
    return {"research": facts, "steps": 1}  # appended, thanks to operator.add


def writer(state: State) -> dict:
    draft = f"Notes on {state['task']}:\n" + "\n".join(f"- {f}" for f in state["research"])
    print("  writer: wrote a draft")
    return {"draft": draft, "steps": 1}


# ---- routing: a function that returns the name of the next node --------------


def route(state: State) -> Literal["researcher", "writer", "__end__"]:
    if state["steps"] >= MAX_STEPS or state["next"] == "finish":
        return END
    return state["next"]


def build_graph():
    graph = StateGraph(State)
    graph.add_node("supervisor", supervisor)
    graph.add_node("researcher", researcher)
    graph.add_node("writer", writer)

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route)  # supervisor -> researcher | writer | END
    graph.add_edge("researcher", "supervisor")  # workers always report back
    graph.add_edge("writer", "supervisor")
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()

    print("THE GRAPH (paste into https://mermaid.live to see it drawn):")
    print(app.get_graph().draw_mermaid())

    print("RUN 1: invoke() runs to the end and returns the final state")
    final = app.invoke({"task": "SQL joins", "research": [], "draft": "", "next": "", "steps": 0})
    print(f"\nfinal steps={final['steps']}\n{final['draft']}\n")

    print("RUN 2: stream() shows each node's update as it happens")
    start = {"task": "Python lists", "research": [], "draft": "", "next": "", "steps": 0}
    for update in app.stream(start, stream_mode="updates"):
        node, changes = next(iter(update.items()))
        print(f"    [{node}] changed {list(changes)}")