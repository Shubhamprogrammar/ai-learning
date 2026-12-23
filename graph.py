import operator
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command
import asyncio

class State(TypedDict):
   text: str
   cleaned: str
   word_count: str
   is_long: bool
   logs: Annotated[list[str], operator.add]
   result: str

def input_node(state: State):
   print("input node got:", state["text"])
   return {"cleaned":state["text"].strip(), "logs":["input:cleaned the text"]}

async def process_node(state:State) -> Command[Literal["summarize", "shout"]]:
   words = state["cleaned"].split()
   is_long = len(words)>3
   await asyncio.sleep(2)
   return Command(update={
       "word_count":len(words),
       "is_long":len(words)>3,
       "logs":["process:processed the node"],
       "result":state["cleaned"].upper(),
   },
   goto="summarize" if is_long else "shout")

def summarize_node(state:State):
   words = state["cleaned"].split()
   return {"result":" ".join(words[:3])+"...", "logs":["summarize:summarize the node"]}

# def route_by_length(state:State):
#    if state["is_long"]:
#        return "summarize"
#    return "shout"

def shout_node(state:State):
   return {
       "result":state["result"]+"!!!",
       "logs":["shout:Shout out for node"]
   }

def output_node(state:State):
   print("Output node result:", state["result"])
   print("words:",state["word_count"],"Long:",state["is_long"])
   return {"logs":["output:result for node"]}

builder = StateGraph(State)

builder.add_node("input",input_node)
builder.add_node("process", process_node)
builder.add_node("summarize", summarize_node)
builder.add_node("shout", shout_node)
builder.add_node("output", output_node)

builder.add_edge(START, "input")
builder.add_edge("input","process")
# builder.add_conditional_edges("process",route_by_length, ["summarize", "shout"])
builder.add_edge("shout","output")
builder.add_edge("summarize","output")
builder.add_edge("output",END)

graph = builder.compile()

# for step in graph.stream({"text":"This is shubham studying AI/ML"}, stream_mode="values"):
#    print(step)

# final_state = graph.invoke({"text":" hello langgraph "})
# print("Final state:", final_state)

# print(graph.get_graph().draw_mermaid())

# for step in graph.stream({"text":"Hello world"}, stream_mode="updates"):
#    print(step)

async def main():
   final_state = await graph.ainvoke({"text":" hello shubham "})
   print("Final state:", final_state)

asyncio.run(main())
