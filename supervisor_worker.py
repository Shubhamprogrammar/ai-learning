"""Supervisor–Worker: a team lead who manages workers.

The supervisor LLM looks at the conversation so far and picks which worker
acts next. Each worker does its job and reports back to the supervisor, which
decides again. This repeats until the supervisor chooses FINISH.

           ┌──→ researcher ──┐
    START → supervisor ←──→ writer
           └──→ reviewer ───┘
           └──→ END (FINISH)

Compared with planner_executor.py: there the order is fixed up front. Here
the supervisor decides after every turn, so it can send work back, for
example to the writer again when the reviewer asks for changes.

Run:  .venv/bin/python supervisor_worker.py
"""

import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
MAX_TURNS = 6  # stops the supervisor from looping forever

# Each worker is just a name and a system prompt.
WORKERS = {
    "researcher": "You are a researcher. List the key facts and figures needed "
                  "for the task, as short bullet points.",
    "writer": "You are a writer. Using the research in the conversation, write "
              "the final text the user asked for. If a reviewer asked for "
              "changes, apply them.",
    "reviewer": "You are a strict reviewer. Check the latest draft. Reply "
                "'APPROVED' if it is good, otherwise list what to change.",
}


class Route(BaseModel):
    next: Literal["researcher", "writer", "reviewer", "FINISH"] = Field(
        description="Who acts next, or FINISH when the reviewer has approved the draft"
    )
    reason: str = Field(description="One short sentence explaining the choice")


class State(MessagesState):
    turns: int


# ---------- Supervisor ----------

def supervisor(state: State) -> Command[Literal["researcher", "writer", "reviewer", "__end__"]]:
    turns = state.get("turns", 0)
    if turns >= MAX_TURNS:
        print("[supervisor] turn limit reached, finishing")
        return Command(goto=END)

    decision = llm.with_structured_output(Route).invoke([
        SystemMessage(
            "You are a team lead managing a researcher, a writer and a reviewer. "
            "Read the conversation and choose who acts next. The usual order is "
            "researcher, then writer, then reviewer. If the reviewer asked for "
            "changes, send it back to the writer. Choose FINISH once the reviewer "
            "has replied APPROVED."
        ),
        *state["messages"],
    ])
    print(f"[supervisor] → {decision.next}: {decision.reason}")

    if decision.next == "FINISH":
        return Command(goto=END)
    return Command(goto=decision.next, update={"turns": turns + 1})


# ---------- Workers ----------

def make_worker(name: str, prompt: str):
    """Builds a worker node. All three work the same way, only the prompt differs."""
    def worker(state: State):
        response = llm.invoke([
            SystemMessage(prompt),
            *state["messages"],
            HumanMessage(f"You are the {name}. Do your part now."),
        ])
        # name= marks which worker wrote this message, so the others can tell.
        return {"messages": [AIMessage(response.text, name=name)]}
    return worker


# ---------- Graph ----------

builder = StateGraph(State)
builder.add_node("supervisor", supervisor)
for name, prompt in WORKERS.items():
    builder.add_node(name, make_worker(name, prompt))
    builder.add_edge(name, "supervisor")  # every worker reports back to the supervisor

builder.add_edge(START, "supervisor")
# No edges out of the supervisor: Command(goto=...) does the routing.

graph = builder.compile()


if __name__ == "__main__":
    task = "Write a 100-word LinkedIn post about why Python is good for beginners."
    for step in graph.stream({"messages": [HumanMessage(task)]}, stream_mode="updates"):
        for node, update in step.items():
            if node in WORKERS and update:
                print(f"\n--- {node} ---\n{update['messages'][-1].text}\n")
