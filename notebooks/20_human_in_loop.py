from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END
from pydantic import BaseModel
from langgraph.types import interrupt,Command
from langgraph.checkpoint.memory import InMemorySaver
from typing import Literal


class MailState(BaseModel):
    query:str =""
    draft:str =""
    human_feedback:str =""
    final_responce:str=""

llm = ChatGroq(model="openai/gpt-oss-20b")


def DraftEmailNode(state:MailState)->MailState:
    if state.human_feedback:
        draft =llm.invoke(f"""
                          Rewrite the draft email for :{state.query}
                          you have genrate the draft email:{state.draft},
                          Human feedback to apply: {state.human_feedback},
                          

""").content
    else:
     draft = llm.invoke(state.query).content
    state.draft= draft
    return state


def HumanFeedbackNode(state:MailState)-> MailState:
    feedback=interrupt({"draft_email":state.draft,
                        "question":"Do you want continue re-write the email"})
    fb=(feedback or "").strip().lower()

    if fb in ("approved","ok","yes"):
        state.human_feedback=""
        return state
    else:
        state.human_feedback=feedback
        return state

def FinalizeNode(state:MailState)->MailState:
    if state.human_feedback:
        state.final_responce= state.human_feedback
        return state
    else:
        print("Email Sent Successfully.......")
        state.final_responce= "Email Sent Successfully"
        return state

def Condition_routing(state:MailState)-> Literal["draft","final"]:
    if state.human_feedback:
        return "draft"
    return "final"

# Create Grafh

graph_builder = StateGraph(MailState)

# Create Node

graph_builder.add_node("draft",DraftEmailNode)
graph_builder.add_node("human_fb",HumanFeedbackNode)
graph_builder.add_node("final",FinalizeNode)

# Create Edges

graph_builder.add_edge(START,"draft")
graph_builder.add_edge("draft","human_fb")
graph_builder.add_conditional_edges("human_fb",Condition_routing)
graph_builder.add_edge("final",END)

# compile

graph= graph_builder.compile(checkpointer=InMemorySaver())

from IPython.display import Image
Image(graph.get_graph().draw_mermaid_png())

config={"configurable":{"thread_id":"1"}}

res = graph.invoke({"query":"i want to sent email for medical leave ,dates will be 2nd june to 5 june "} ,config=config)
print(res)

res = graph.invoke(Command(resume="I want to change date a new date is 4th june to 7th june "),config=config)
print(res["draft"])

res = graph.invoke(Command(resume="yes"),config=config)
print(res["draft"])




