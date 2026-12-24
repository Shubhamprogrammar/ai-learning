import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

# ---------- 1. Tools ----------
@tool
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a+b

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers"""
    return a*b

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"It is 24°C and sunny in {city}."

tools = [add, multiply, get_weather]

# ---------- 2. LLM with tools ----------
llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
llm_with_tools = llm.bind_tools(tools)  # tells the model which tools exist

# ---------- 3. Agent node (Reason) ----------
def agent(state: MessagesState):
    response = llm_with_tools.invoke([
        SystemMessage("You are a helpful assistant. Use the tools for maths and weather."),
        *state["messages"],
    ])
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("agent",agent)
builder.add_node("tools",ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent",tools_condition)
builder.add_edge("tools","agent")

graph = builder.compile()

def run(question: str):
    print(f"\n========== {question} ==========")
    for step in graph.stream(
        {"messages": [HumanMessage(question)]},
        {"recursion_limit": 10},
        stream_mode="updates",
    ):
        for node, update in step.items():
            print(f"\n--- {node} ---")
            for message in update["messages"]:
                message.pretty_print()

if __name__ == "__main__":
    run("What is (3 + 5) × 12?")
    run("What's the weather in Mumbai?")
    run("Hi, who are you?")