"""Human-in-the-Loop: ask a human before acting.

The LLM drafts an email, then the graph PAUSES and waits for you. You can
approve it (it gets "sent"), reject it, or type feedback to get a new draft.

    START → draft_email → human_review ──approve──→ send_email → END
                 ↑              │
                 └──feedback────┤
                                └──reject──→ END

How pausing works:
  1. interrupt(...) inside a node stops the graph and saves its state.
  2. invoke() returns, with the pause details under the "__interrupt__" key.
  3. You call invoke(Command(resume=your_answer), config) to continue.
     interrupt(...) then returns your_answer inside the node.

Pausing needs a checkpointer (to save the state) and a thread_id (to know
which saved run to continue).

Run:  .venv/bin/python human_in_the_loop.py
"""

import os
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


class State(TypedDict):
    request: str
    draft: str
    feedback: str
    status: str


# ---------- Nodes ----------

def draft_email(state: State):
    """Writes the email. On a retry, it uses the human's feedback."""
    prompt = f"Write a short email: {state['request']}"
    if state.get("feedback"):
        prompt += (f"\n\nYour previous draft:\n{state['draft']}\n\n"
                   f"The human asked for these changes: {state['feedback']}")

    response = llm.invoke([
        SystemMessage("You write short, polite work emails. Reply with the email only."),
        HumanMessage(prompt),
    ])
    return {"draft": response.text}


def human_review(state: State) -> Command[Literal["draft_email", "send_email", "__end__"]]:
    """Pauses the graph until a human answers.

    Important: when the graph resumes, this node runs again FROM THE TOP,
    and interrupt() returns the answer the second time. So don't put
    anything before interrupt() that must only happen once.
    """
    answer = interrupt({
        "draft": state["draft"],
        "question": "Type 'approve', 'reject', or the changes you want",
    })

    answer = answer.strip()
    if answer.lower() == "approve":
        return Command(goto="send_email")
    if answer.lower() == "reject":
        return Command(goto=END, update={"status": "rejected"})
    return Command(goto="draft_email", update={"feedback": answer})


def send_email(state: State):
    """The risky action that needed approval. Faked here: it only prints."""
    print("\n📧 Sending email (fake)...")
    return {"status": "sent"}


# ---------- Graph ----------

builder = StateGraph(State)
builder.add_node("draft_email", draft_email)
builder.add_node("human_review", human_review)
builder.add_node("send_email", send_email)

builder.add_edge(START, "draft_email")
builder.add_edge("draft_email", "human_review")
builder.add_edge("send_email", END)
# No edges out of human_review: Command(goto=...) does the routing.

graph = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "email-1"}}
    result = graph.invoke(
        {"request": "Tell my manager I will be on leave next Friday for a family function."},
        config,
    )

    # Every time the graph pauses, show the draft and ask for an answer.
    while "__interrupt__" in result:
        pause = result["__interrupt__"][0].value
        print("\n========== Draft ==========")
        print(pause["draft"])
        answer = input(f"\n{pause['question']}: ")
        result = graph.invoke(Command(resume=answer), config)

    print(f"\nStatus: {result['status']}")
