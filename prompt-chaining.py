import os
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit('Set your key first: export OPENAI_API_KEY="your-key"')

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


class State(TypedDict):
    document: str
    key_points: list[str]
    summary: str
    email: str


class KeyPoints(BaseModel):
    key_points: list[str] = Field(
        description="Important facts, decisions and deadlines. Empty if there are none."
    )

def extract(state: State):
    result = llm.with_structured_output(KeyPoints).invoke([
        SystemMessage(
            "Extract the key points from the document. "
            "Use only what it says. Return an empty list if it has no useful content."
        ),
        HumanMessage(state["document"]),
    ])
    return {"key_points": result.key_points}


def summarize(state: State):
    points = "\n".join(f"- {p}" for p in state["key_points"])
    response = llm.invoke([
        SystemMessage("Write a clear 2-3 sentence summary from these key points."),
        HumanMessage(points),
    ])
    return {"summary": response.text}


def write_email(state: State):
    response = llm.invoke([
        SystemMessage(
            "Turn this summary into a short, professional email to the team. "
            "Include a subject line. Do not add new facts."
        ),
        HumanMessage(state["summary"]),
    ])
    return {"email": response.text}

def check_points(state: State):
    return "summarize" if state["key_points"] else END


builder = StateGraph(State)

builder.add_node("extract", extract)
builder.add_node("summarize", summarize)
builder.add_node("write_email", write_email)

builder.add_edge(START, "extract")
builder.add_conditional_edges("extract", check_points, ["summarize", END])
builder.add_edge("summarize", "write_email")
builder.add_edge("write_email", END)

graph = builder.compile()

if __name__ == "__main__":
    document = """
    Project meeting, Monday. The payment page is failing for 5% of users.
    Rahul will fix it by Friday. The mobile app launch moves from 10 January
    to 20 January. Priya will inform the customers.
    """

    for step in graph.stream({"document": document}, stream_mode="updates"):
        for node, update in step.items():
            print(f"\n=== {node} ===")
            for value in update.values():
                print(value)