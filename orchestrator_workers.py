"""Orchestrator–Workers: decompose and delegate ("divide the work").

The orchestrator LLM decides HOW MANY subtasks there are and WHAT they are.
Each subtask goes to its own worker with Send, the workers run in parallel,
and a synthesizer combines their results.

    START → orchestrator ──Send × N──→ worker → synthesizer → END

Compared with research.py: there the 3 subtopics were fixed in code. Here the
LLM picks them, so the number of workers can change from one topic to another.

Run:  .venv/bin/python orchestrator_workers.py
"""

import operator
import os
from typing import Annotated, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


# ---------- Structured output for the orchestrator ----------

class Section(BaseModel):
    title: str = Field(description="The section heading")
    brief: str = Field(description="What this section must cover, in one or two sentences")


class Plan(BaseModel):
    sections: list[Section] = Field(
        description="Between 2 and 5 sections that together cover the topic, with no overlap"
    )


# ---------- State ----------

class State(TypedDict):
    topic: str
    sections: list[Section]
    # Several workers write here in the same step, so it needs a reducer.
    completed: Annotated[list[str], operator.add]
    report: str


class WorkerState(TypedDict):
    """What ONE worker receives through Send. It cannot see the main State."""
    topic: str
    section: Section


# ---------- Nodes ----------

def orchestrator(state: State):
    """Breaks the task into sections. The LLM decides how many."""
    plan = llm.with_structured_output(Plan).invoke([
        SystemMessage("You plan short reports. Break the topic into sections."),
        HumanMessage(f"Topic: {state['topic']}"),
    ])
    print(f"[orchestrator] planned {len(plan.sections)} sections:")
    for section in plan.sections:
        print(f"  - {section.title}")
    return {"sections": plan.sections}


def assign_workers(state: State):
    """One Send per section, so LangGraph starts one worker for each."""
    return [
        Send("worker", {"topic": state["topic"], "section": section})
        for section in state["sections"]
    ]


def worker(state: WorkerState):
    """Writes ONE section. Runs in parallel with the other workers."""
    section = state["section"]
    response = llm.invoke([
        SystemMessage("You write one section of a report. Under 120 words. "
                      "No heading: it is added for you."),
        HumanMessage(f"Report topic: {state['topic']}\n"
                     f"Section: {section.title}\n"
                     f"It must cover: {section.brief}"),
    ])
    print(f"[worker] finished: {section.title}")
    return {"completed": [f"## {section.title}\n\n{response.text}"]}


def synthesizer(state: State):
    """Runs once, after ALL the workers have finished."""
    report = f"# {state['topic']}\n\n" + "\n\n".join(state["completed"])
    return {"report": report}


# ---------- Graph ----------

builder = StateGraph(State)
builder.add_node("orchestrator", orchestrator)
builder.add_node("worker", worker)
builder.add_node("synthesizer", synthesizer)

builder.add_edge(START, "orchestrator")
builder.add_conditional_edges("orchestrator", assign_workers, ["worker"])
builder.add_edge("worker", "synthesizer")
builder.add_edge("synthesizer", END)

graph = builder.compile()


if __name__ == "__main__":
    final_state = graph.invoke({"topic": "How UPI changed payments in India"})
    print("\n" + final_state["report"])
