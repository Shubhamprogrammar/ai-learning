"""Planner–Executor: plan first, execute later.

The planner writes the whole plan up front. Then the executor carries it out
ONE step at a time, in order, and each step can use the results of the steps
before it. When every step is done, the finalizer writes the answer.

    START → planner → executor ⟲ (once per step) → finalizer → END

Compared with orchestrator_workers.py: there the subtasks are independent and
run in parallel. Here the steps depend on each other, so they run in sequence.

Run:  .venv/bin/python planner_executor.py
"""

import operator
import os
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


class Plan(BaseModel):
    steps: list[str] = Field(
        description="3 to 5 short, concrete steps, in the order they must be done"
    )


class State(TypedDict):
    task: str
    steps: list[str]
    current: int                                   # index of the next step to run
    results: Annotated[list[str], operator.add]    # one entry per finished step
    answer: str


# ---------- Nodes ----------

def planner(state: State):
    """Runs once: writes the full plan before anything is executed."""
    plan = llm.with_structured_output(Plan).invoke([
        SystemMessage("You are a planner. Break the task into steps. "
                      "Do not do the steps yourself."),
        HumanMessage(state["task"]),
    ])
    print("[planner] plan:")
    for number, step in enumerate(plan.steps, 1):
        print(f"  {number}. {step}")
    return {"steps": plan.steps, "current": 0}


def executor(state: State):
    """Runs ONE step, using the results of the earlier steps."""
    index = state["current"]
    step = state["steps"][index]
    done_so_far = "\n\n".join(state.get("results", [])) or "Nothing yet."

    response = llm.invoke([
        SystemMessage("You carry out one step of a plan. Be concise: under 100 words."),
        HumanMessage(f"Overall task: {state['task']}\n\n"
                     f"Results of earlier steps:\n{done_so_far}\n\n"
                     f"Now do this step: {step}"),
    ])
    print(f"[executor] done step {index + 1}: {step}")
    return {
        "results": [f"Step {index + 1} ({step}):\n{response.text}"],
        "current": index + 1,
    }


def route(state: State):
    """Loop back to the executor until every step has run."""
    if state["current"] < len(state["steps"]):
        return "executor"
    return "finalizer"


def finalizer(state: State):
    """Turns the step results into one final answer."""
    response = llm.invoke([
        SystemMessage("Combine the step results into one clear final answer for the user."),
        HumanMessage(f"Task: {state['task']}\n\nStep results:\n\n"
                     + "\n\n".join(state["results"])),
    ])
    return {"answer": response.text}


# ---------- Graph ----------

builder = StateGraph(State)
builder.add_node("planner", planner)
builder.add_node("executor", executor)
builder.add_node("finalizer", finalizer)

builder.add_edge(START, "planner")
builder.add_edge("planner", "executor")
builder.add_conditional_edges("executor", route, ["executor", "finalizer"])
builder.add_edge("finalizer", END)

graph = builder.compile()


if __name__ == "__main__":
    final_state = graph.invoke(
        {"task": "Plan a 3-day trip to Jaipur for 2 people on a budget of ₹15,000."},
        {"recursion_limit": 20},
    )
    print("\n========== Answer ==========")
    print(final_state["answer"])
