
from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel
from typing import Annotated

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver


# 1. Define Chat State
class ChatState(BaseModel):
    messages: Annotated[list, add_messages]


# 2. Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b"
)


# 3. Create Chatbot Node
def chatBotNode(state: ChatState) -> ChatState:

    res = llm.invoke(state.messages)

    return ChatState(
        messages=[res]
    )


# 4. Initialize Memory
memory = InMemorySaver()


# 5. Create State Graph
graph = StateGraph(ChatState)

graph.add_node("chatBot", chatBotNode)

graph.add_edge(START, "chatBot")
graph.add_edge("chatBot", END)


# 6. Compile Graph with Checkpointer
app = graph.compile(checkpointer=memory)


# 7. Run Chatbot
def startChatbot():

    config = {"configurable": {"thread_id": "1"}}

    while True:
        msg = input("You: ")

        if msg.lower() == "exit":
            print("Chatbot stopped!")
            break

        response = app.invoke(
            {"messages": [("user", msg)]},
            config=config
        )

        print("Bot:", response["messages"][-1].content)


startChatbot()

   