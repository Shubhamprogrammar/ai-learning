import os
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


class State(TypedDict):
    message: str
    category: str
    reply: str


# 1. The router's output: the AI may ONLY pick one of these three values
class Route(BaseModel):
    category: Literal["bug", "feature", "question"] = Field(
        description=(
            "bug: something is broken or not working. "
            "feature: a request for something new. "
            "question: asking how something works."
        )
    )


# 2. The router node: classifies the message
def classify(state: State):
    result = llm.with_structured_output(Route).invoke([
        SystemMessage("Classify the customer message."),
        HumanMessage(state["message"]),
    ])
    print("res",result)
    return {"category": result.category}


# 3. One specialised handler per category, each with its own prompt
def handle_bug(state: State):
    response = llm.invoke([
        SystemMessage("You are a support engineer. Apologise, ask for steps to "
                      "reproduce, device and app version."),
        HumanMessage(state["message"]),
    ])
    return {"reply": response.text}


def handle_feature(state: State):
    response = llm.invoke([
        SystemMessage("You are a product manager. Thank them, restate the request "
                      "in one line, and say it has been logged. Promise no dates."),
        HumanMessage(state["message"]),
    ])
    return {"reply": response.text}


def handle_question(state: State):
    response = llm.invoke([
        SystemMessage("You are a helpful support agent. Answer clearly in a few steps."),
        HumanMessage(state["message"]),
    ])
    return {"reply": response.text}


# 4. The routing function: reads the state, returns the name of the next node
def route(state: State):
    return state["category"]


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("handle_bug", handle_bug)
builder.add_node("handle_feature", handle_feature)
builder.add_node("handle_question", handle_question)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {"bug": "handle_bug", "feature": "handle_feature", "question": "handle_question"},
)
builder.add_edge("handle_bug", END)
builder.add_edge("handle_feature", END)
builder.add_edge("handle_question", END)

graph = builder.compile()

if __name__ == "__main__":
    for msg in [
        "The app crashes every time I open the payments screen.",
        "Can you add dark mode?",
        "How do I change my registered email?",
    ]:
        result = graph.invoke({"message": msg})
        print(f"\n[{result['category']}] {msg}\n{result['reply']}")