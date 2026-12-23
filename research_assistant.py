"""AI Research Assistant: plan -> 3 parallel research workers -> final report.

Setup:  export OPENAI_API_KEY="your-key"
Run:    .venv/bin/python research_assistant.py
"""

import os
from pathlib import Path
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
GRAPH_FILE = Path(__file__).with_name("research_graph.mmd")


# ---------- State ----------

class Finding(TypedDict):
    subtopic: str
    content: str


def merge_findings(current: list[Finding], new: list[Finding] | None):
    """Reducer: append each worker's findings; None clears the list.

    A plain operator.add would also keep the findings of earlier topics,
    because the checkpointer saves the state between turns.
    """
    if new is None:
        return []
    return current + new


class ResearchState(MessagesState):  # MessagesState provides `messages`
    topic: str
    subtopics: list[str]
    findings: Annotated[list[Finding], merge_findings]


class WorkerState(TypedDict):
    """The private input each worker receives through Send."""
    topic: str
    subtopic: str


class ResearchPlan(BaseModel):
    """Structured output that the planner LLM must return."""
    topic: str = Field(description="The research topic, understandable on its own")
    subtopics: list[str] = Field(
        description="Exactly three distinct subtopics", min_length=3, max_length=3
    )


# ---------- Graph ----------

def build_graph(llm):
    def planner(state: ResearchState):
        plan = llm.with_structured_output(ResearchPlan).invoke([
            SystemMessage(
                "You plan research. Split the user's latest request into exactly "
                "three distinct subtopics that do not overlap. If it is a follow-up, "
                "use the conversation to work out what it refers to."
            ),
            *state["messages"],
        ])
        return {
            "topic": plan.topic,
            "subtopics": plan.subtopics,
            "findings": None,  # clear the previous topic's findings
        }

    def assign_workers(state: ResearchState):
        # One Send per subtopic: LangGraph runs these workers in parallel.
        return [
            Send("researcher", {"topic": state["topic"], "subtopic": subtopic})
            for subtopic in state["subtopics"]
        ]

    def researcher(state: WorkerState):
        response = llm.invoke([
            SystemMessage(
                "You are a researcher. Write focused notes on the given subtopic: "
                "key facts, examples and open questions. Stay under 250 words and "
                "say so when you are unsure about something."
            ),
            HumanMessage(f"Topic: {state['topic']}\nSubtopic: {state['subtopic']}"),
        ])
        return {
            "findings": [{"subtopic": state["subtopic"], "content": response.text}]
        }

    def write_report(state: ResearchState):
        notes = "\n\n".join(
            f"## {f['subtopic']}\n{f['content']}" for f in state["findings"]
        )
        response = llm.invoke([
            SystemMessage(
                "Combine the research notes into one Markdown report with a title, "
                "a short introduction, a section per subtopic and a conclusion. "
                "Remove repetition and use only information from the notes."
            ),
            HumanMessage(f"Topic: {state['topic']}\n\nResearch notes:\n\n{notes}"),
        ])
        # Saving the report as a message makes it part of the conversation.
        return {"messages": [AIMessage(response.text)]}

    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner)
    builder.add_node("researcher", researcher)
    builder.add_node("write_report", write_report)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", assign_workers, ["researcher"])
    builder.add_edge("researcher", "write_report")  # runs once, after all workers
    builder.add_edge("write_report", END)

    return builder.compile(checkpointer=InMemorySaver())


# ---------- Running it ----------

def visualize(graph):
    drawing = graph.get_graph()
    print(drawing.draw_ascii())
    GRAPH_FILE.write_text(drawing.draw_mermaid())
    print(f"\nMermaid diagram saved to {GRAPH_FILE.name} (paste into https://mermaid.live)")


def run_research(graph, request: str, config: dict):
    """Stream node updates, plus the final report token by token."""
    for mode, data in graph.stream(
        {"messages": [HumanMessage(request)]},
        config,
        stream_mode=["updates", "messages"],
    ):
        if mode == "messages":
            chunk, metadata = data
            # The finished AIMessage is streamed too; print only the LLM's chunks.
            if (
                metadata["langgraph_node"] == "write_report"
                and chunk.type == "AIMessageChunk"
            ):
                print(chunk.text, end="", flush=True)
            continue

        for node, update in data.items():
            if node == "planner":
                print(f"\n[planner] {update['topic']}")
                for number, subtopic in enumerate(update["subtopics"], 1):
                    print(f"  {number}. {subtopic}")
            elif node == "researcher":
                print(f"[researcher] finished: {update['findings'][0]['subtopic']}")
            elif node == "write_report":
                print("\n\n[write_report] done")


def main():
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit('Set your key first: export OPENAI_API_KEY="your-key"')

    graph = build_graph(ChatOpenAI(model=MODEL))
    visualize(graph)

    # The same thread_id on every turn is what keeps the conversation history.
    config = {"configurable": {"thread_id": "research-session"}}

    while True:
        try:
            request = input("\nResearch topic (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if request.lower() in {"quit", "exit"}:
            break
        if request:
            run_research(graph, request, config)


if __name__ == "__main__":
    main()