"""Agent Handoff: one agent passes control to another.

A customer support chat with three agents. Each one either answers the
customer itself or hands the conversation to the agent that fits better.
The agent who answered last stays "active", so your next message goes
straight to them.

    START ──(active agent)──→ triage ⇄ billing ⇄ tech ──→ END

Compared with supervisor_worker.py: there is no boss here. Each agent
decides by itself whether to keep the conversation or pass it on.

Handoff is done with Command(goto=other_agent): the agent updates the state
AND chooses the next node in one return.

Run:  .venv/bin/python agent_handoff.py
"""

import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
MAX_HOPS = 2  # max handoffs per customer message, so agents can't pass it around forever

AGENTS = {
    "triage": "You are the front desk of an online shop. Greet the customer and "
              "answer general questions. Hand off payment, refund and invoice "
              "questions to billing, and bugs, errors and login problems to tech.",
    "billing": "You are the billing agent. Help with payments, refunds and invoices. "
               "Hand off anything else to triage, or technical problems to tech.",
    "tech": "You are the technical support agent. Help with bugs, errors, app "
            "problems and login. Hand off anything else to triage, or payment "
            "questions to billing.",
}


class Reply(BaseModel):
    handoff_to: Literal["none", "triage", "billing", "tech"] = Field(
        description="The agent to transfer the customer to, or 'none' to answer yourself"
    )
    message: str = Field(
        description="Your reply to the customer. If you hand off, one short line "
                    "telling them you are transferring them."
    )


class State(MessagesState):
    active_agent: str  # who answers the next customer message
    hops: int          # handoffs during the current customer message


# ---------- Agents ----------

def make_agent(name: str, prompt: str):
    def agent(state: State) -> Command[Literal["triage", "billing", "tech", "__end__"]]:
        hops = state.get("hops", 0)
        rules = (f"\nYou are the '{name}' agent and are talking to the customer now. "
                 "If the request is unclear, ask a question instead of handing off.")
        if hops >= MAX_HOPS:
            rules += " You cannot transfer again: set handoff_to to 'none' and answer yourself."

        reply = llm.with_structured_output(Reply).invoke([
            SystemMessage(prompt + rules),
            *state["messages"],
        ])
        message = AIMessage(reply.message, name=name)
        target = reply.handoff_to

        if target not in ("none", name) and hops < MAX_HOPS:
            # Handoff: make the other agent active and go there now. The transfer line
            # is shown but not saved, so the next agent can't copy it.
            print(f"   ({name} → {target}) {reply.message}")
            return Command(
                goto=target,
                update={"active_agent": target, "hops": hops + 1},
            )

        # Answer: this agent stays active for the customer's next message.
        return Command(goto=END, update={"messages": [message], "active_agent": name})
    return agent


def start_with_active_agent(state: State):
    """Each new customer message goes to whoever answered last (triage at first)."""
    return state.get("active_agent", "triage")


# ---------- Graph ----------

builder = StateGraph(State)
for name, prompt in AGENTS.items():
    builder.add_node(name, make_agent(name, prompt))

builder.add_conditional_edges(START, start_with_active_agent, list(AGENTS))
# No other edges: each agent routes itself with Command(goto=...).

# The checkpointer remembers the conversation and active_agent between messages.
graph = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    config = {"configurable": {"thread_id": "customer-1"}}
    print("Chat with support. Try: 'I was charged twice' or 'the app crashes on login'. "
          "Type 'quit' to stop.")

    while True:
        text = input("\nYou: ").strip()
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue

        # hops: 0 resets the handoff counter for this new message.
        for step in graph.stream(
            {"messages": [HumanMessage(text)], "hops": 0}, config, stream_mode="updates"
        ):
            for node, update in step.items():
                if update and update.get("messages"):
                    print(f"[{node}] {update['messages'][-1].text}")
