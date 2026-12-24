"""Hierarchical Multi-Agent: several layers of management, like a company.

A top supervisor manages two TEAMS. Each team is its own graph (a subgraph)
with its own supervisor and workers. The top supervisor only talks to the
teams, never to the workers directly.

                      top supervisor
                     /              \
            research_team          writing_team        ← subgraphs
            /          \            /         \
       searcher   fact_checker   writer      editor    ← workers

Compared with supervisor_worker.py: that is ONE supervisor with workers.
Here a supervisor manages other supervisors. This keeps each supervisor's
choice small, which helps when there are many workers.

How a subgraph works as a node: a compiled graph can be passed to
add_node like a function. It shares the `messages` key with the parent,
so the team sees the conversation and its messages are added to it.

Run:  .venv/bin/python hierarchical_multi_agent.py
"""

import os
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.types import Command
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))


# ---------- State ----------
# Each level has its own turn counter with a DIFFERENT name. If both used
# "turns", a team would overwrite the top supervisor's counter.

class TopState(MessagesState):
    top_turns: int


class TeamState(MessagesState):
    team_turns: int


# ---------- Routing choices, one per supervisor ----------

class TopRoute(BaseModel):
    next: Literal["research_team", "writing_team", "FINISH"] = Field(
        description="Which team works next, or FINISH when the final text is done"
    )


class ResearchRoute(BaseModel):
    next: Literal["searcher", "fact_checker", "FINISH"] = Field(
        description="Which worker acts next, or FINISH when the facts are checked"
    )


class WritingRoute(BaseModel):
    next: Literal["writer", "editor", "FINISH"] = Field(
        description="Which worker acts next, or FINISH when the text is edited"
    )


# ---------- Building blocks ----------

def make_supervisor(name: str, prompt: str, route_schema, counter: str, max_turns: int):
    """Builds a supervisor node. The same code works at every level."""
    def supervisor(state) -> Command:
        turns = state.get(counter, 0)
        if turns >= max_turns:
            print(f"[{name}] turn limit reached, finishing")
            return Command(goto=END)

        decision = llm.with_structured_output(route_schema).invoke([
            SystemMessage(prompt),
            *state["messages"],
        ])
        print(f"[{name}] → {decision.next}")

        if decision.next == "FINISH":
            return Command(goto=END)
        return Command(goto=decision.next, update={counter: turns + 1})
    return supervisor


def make_worker(name: str, prompt: str):
    def worker(state: TeamState):
        response = llm.invoke([
            SystemMessage(prompt),
            *state["messages"],
            HumanMessage(f"You are the {name}. Do your part now."),
        ])
        return {"messages": [AIMessage(response.text, name=name)]}
    return worker


def make_team(team_name: str, supervisor_prompt: str, route_schema, workers: dict[str, str]):
    """Builds one team as its own compiled graph: a supervisor plus its workers."""
    builder = StateGraph(TeamState)
    builder.add_node(
        "supervisor",
        make_supervisor(f"{team_name} lead", supervisor_prompt, route_schema,
                        counter="team_turns", max_turns=4),
    )
    for worker_name, worker_prompt in workers.items():
        builder.add_node(worker_name, make_worker(worker_name, worker_prompt))
        builder.add_edge(worker_name, "supervisor")
    builder.add_edge(START, "supervisor")
    return builder.compile()


# ---------- Layer 2: the teams ----------

research_team = make_team(
    "research_team",
    "You lead the research team. First the searcher gathers facts, then the "
    "fact_checker checks them. Choose FINISH once the facts have been checked.",
    ResearchRoute,
    {
        "searcher": "You gather 4 to 6 key facts for the task, as bullet points.",
        "fact_checker": "You check the searcher's facts. Remove or correct anything "
                        "doubtful, and give the final list of facts.",
    },
)

writing_team = make_team(
    "writing_team",
    "You lead the writing team. First the writer writes the text from the "
    "checked facts, then the editor polishes it. Choose FINISH once it is edited.",
    WritingRoute,
    {
        "writer": "You write the text the user asked for, using only the checked facts.",
        "editor": "You edit the latest draft for clarity and length, and give the "
                  "final version only.",
    },
)


# ---------- Layer 1: the top supervisor ----------

builder = StateGraph(TopState)
builder.add_node(
    "top_supervisor",
    make_supervisor(
        "top supervisor",
        "You manage two teams. research_team finds and checks facts. writing_team "
        "turns the facts into the final text. Usually research comes first, then "
        "writing. Choose FINISH once the edited final text exists.",
        TopRoute,
        counter="top_turns",
        max_turns=4,
    ),
)
builder.add_node("research_team", research_team)  # a whole graph used as one node
builder.add_node("writing_team", writing_team)

builder.add_edge(START, "top_supervisor")
builder.add_edge("research_team", "top_supervisor")  # teams report back to the top
builder.add_edge("writing_team", "top_supervisor")

graph = builder.compile()


if __name__ == "__main__":
    task = "Write a 120-word blog intro on the benefits of electric scooters in Indian cities."
    final_state = graph.invoke({"messages": [HumanMessage(task)]}, {"recursion_limit": 40})

    print("\n========== Final text ==========")
    print(final_state["messages"][-1].text)
