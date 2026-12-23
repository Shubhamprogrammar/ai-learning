import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


class State(TypedDict):
    topic: str
    subtopics: list[str]
    # 3 workers write here in the same step, so this key needs a reducer.
    results: Annotated[list[str], operator.add]
    report: str


# A worker sees only what its Send passes in, not the main State.
class WorkerState(TypedDict):
    topic: str
    subtopic: str


def plan(state: State):
    return {"subtopics": ["history", "uses", "future"]}


def assign_workers(state: State):
    # One Send = one worker run with its own input.
    return [
        Send("worker", {"topic": state["topic"], "subtopic": s})
        for s in state["subtopics"]
    ]


def worker(state: WorkerState):
    print("started:", state["subtopic"])
    time.sleep(2)  # fake research, stands in for an LLM or web search call
    print("finished:", state["subtopic"])
    return {"results": [f"{state['subtopic']} of {state['topic']}: some findings"]}


def combine(state: State):
    # Runs once, after all the workers have finished.
    lines = [f"Report on {state['topic']}"] + [f"- {r}" for r in state["results"]]
    return {"report": "\n".join(lines)}


builder = StateGraph(State)

builder.add_node("plan", plan)
builder.add_node("worker", worker)
builder.add_node("combine", combine)

builder.add_edge(START, "plan")
builder.add_conditional_edges("plan", assign_workers, ["worker"])
builder.add_edge("worker", "combine")
builder.add_edge("combine", END)

graph = builder.compile()


if __name__ == "__main__":
    start = time.perf_counter()
    final_state = graph.invoke({"topic": "AI"})
    print(final_state["report"])
    print(f"Time: {time.perf_counter() - start:.1f}s")
