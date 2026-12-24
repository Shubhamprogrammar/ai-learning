import os
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


class State(TypedDict):
    document: str
    actions: str
    risks: str
    sentiment: str
    report: str


def ask(instruction: str, text: str) -> str:
    return llm.invoke([SystemMessage(instruction), HumanMessage(text)]).text


# Three independent workers: none of them needs another one's output
def find_actions(state: State):
    return {"actions": ask("List the action items with owner and deadline.", state["document"])}


def find_risks(state: State):
    return {"risks": ask("List the risks or problems mentioned. Be brief.", state["document"])}


def find_sentiment(state: State):
    return {"sentiment": ask("In one line: is the overall tone positive, neutral or negative, and why?",
                             state["document"])}


# Aggregator: runs only after ALL three have finished
def combine(state: State):
    report = (
        f"ACTION ITEMS\n{state['actions']}\n\n"
        f"RISKS\n{state['risks']}\n\n"
        f"TONE\n{state['sentiment']}"
    )
    return {"report": report}


builder = StateGraph(State)
builder.add_node("find_actions", find_actions)
builder.add_node("find_risks", find_risks)
builder.add_node("find_sentiment", find_sentiment)
builder.add_node("combine", combine)

# Fan-out: three edges leave START, so all three run in parallel
builder.add_edge(START, "find_actions")
builder.add_edge(START, "find_risks")
builder.add_edge(START, "find_sentiment")

# Fan-in: combine waits for all three
builder.add_edge(["find_actions", "find_risks", "find_sentiment"], "combine")
builder.add_edge("combine", END)

graph = builder.compile()

if __name__ == "__main__":
    document = """
    Project meeting, Monday. The payment page is failing for 5% of users.
    Rahul will fix it by Friday. The mobile app launch moves from 10 January
    to 20 January. Priya will inform the customers.
    """
    for step in graph.stream({"document": document}, stream_mode="updates"):
        print(list(step.keys()))          # watch the order nodes finish in
    print(graph.invoke({"document": document})["report"])