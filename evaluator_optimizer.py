import os
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel, Field

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
MAX_ATTEMPTS = 3


class State(TypedDict):
    topic: str
    draft: str
    feedback: str
    grade: str        
    attempts: int

class Evaluation(BaseModel):
    grade: Literal["pass", "fail"] = Field(description="pass only if ALL the rules are met")
    feedback: str = Field(description="If fail: exactly what to fix. If pass: empty.")

RULES = """1. Under 200 characters.
2. Ends with a question.
3. No hashtags.
4. Includes one specific fact or number."""


def generator(state: State):
    attempts = state.get("attempts", 0) + 1

    if state.get("feedback"):
        # Retry: show the LLM its previous draft and what was wrong with it
        prompt = (
            f"Topic: {state['topic']}\n\n"
            f"Your previous tweet:\n{state['draft']}\n\n"
            f"It was rejected for these reasons:\n{state['feedback']}\n\n"
            "Rewrite it so that it fixes every problem."
        )
    else:
        # First try
        prompt = f"Write a tweet about: {state['topic']}"

    response = llm.invoke([
        SystemMessage(f"You write tweets. Follow these rules exactly:\n{RULES}\n"
                      "Reply with the tweet only."),
        HumanMessage(prompt),
    ])
    draft = response.text.strip().strip('"')  # LLMs sometimes wrap it in quotes

    print(f"\n[generator] attempt {attempts} ({len(draft)} chars):\n{draft}")
    return {"draft": draft, "attempts": attempts}


def evaluator(state: State):
    draft = state["draft"]

    # Check length in code: LLMs are bad at counting characters
    if len(draft) >= 200:
        feedback = f"It is {len(draft)} characters. It must be under 200."
        print(f"[evaluator] fail (code check): {feedback}")
        return {"grade": "fail", "feedback": feedback}

    result = llm.with_structured_output(Evaluation).invoke([
        SystemMessage(
            "You are a strict editor. Check the tweet against each rule, one by one. "
            "Grade it pass only if it meets ALL of them. If it fails, say exactly "
            "which rules it breaks and how to fix them. Ignore rule 1: the "
            f"length has already been checked.\n\nRules:\n{RULES}"
        ),
        HumanMessage(f"Tweet:\n{draft}"),
    ])

    print(f"[evaluator] {result.grade}: {result.feedback or 'all rules met'}")
    return {"grade": result.grade, "feedback": result.feedback}


def route(state: State):
    # Stop when it passes, or after MAX_ATTEMPTS so a strict evaluator can't loop forever
    if state["grade"] == "pass" or state["attempts"] >= MAX_ATTEMPTS:
        return "done"
    return "retry"


builder = StateGraph(State)
builder.add_node("generator", generator)
builder.add_node("evaluator", evaluator)

builder.add_edge(START, "generator")
builder.add_edge("generator", "evaluator")
builder.add_conditional_edges("evaluator", route, {"retry": "generator", "done": END})

graph = builder.compile()


if __name__ == "__main__":
    final_state = graph.invoke({"topic": "AI in healthcare"})
    print("\n========== Result ==========")
    print(final_state["draft"])
    print(f"Grade: {final_state['grade']} after {final_state['attempts']} attempt(s)")
