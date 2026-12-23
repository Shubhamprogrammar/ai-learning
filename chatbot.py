from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END


# MessagesState already has a "messages" field with the add_messages reducer,
# so we return only the new reply and it gets appended to the conversation.
def chatbot(state: MessagesState):
    humans = [m for m in state["messages"] if m.type == "human"]
    # Fake reply for now. With a real LLM this becomes: llm.invoke(state["messages"])
    reply = f"Message {len(humans)}. Your first was: {humans[0].content}"
    return {"messages": [AIMessage(reply)]}


builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()


def main():
    # Each invoke starts with an empty state, so we keep the history here
    # and pass the whole conversation back in every time.
    messages = []
    while True:
        text = input("You: ").strip()
        if text == "quit":
            break
        if not text:
            continue
        messages.append(HumanMessage(text))
        messages = graph.invoke({"messages": messages})["messages"]
        print("Bot:", messages[-1].content)


if __name__ == "__main__":
    main()
