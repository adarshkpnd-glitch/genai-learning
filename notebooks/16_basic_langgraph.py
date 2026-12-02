
from pydantic import BaseModel
from langgraph.graph import StateGraph, START, END
from IPython.display import Image, display


# Step 1: Define State
class GreetState(BaseModel):
    message: str = ""


# Step 2: Initialize Graph
graph = StateGraph(GreetState)


# Step 3: Create First Node
def Greet(state: GreetState):
    print("Executing Greet Node...")

    return {
        "message": f"{state.message} ! All Good !"
    }


# Step 4: Create Second Node
def upperCase(state: GreetState):
    print("Executing UpperCase Node...")

    return {
        "message": state.message.upper()
    }


# Step 5: Register Nodes
graph.add_node("greet", Greet)
graph.add_node("upper_case", upperCase)


# Step 6: Define Edges
graph.add_edge(START, "greet")
graph.add_edge("greet", "upper_case")
graph.add_edge("upper_case", END)


# Step 7: Compile Graph
finalGraph = graph.compile()


# Step 8: Execute Graph
res = finalGraph.invoke({
    "message": "I love LangGraph !"
})


# Step 9: Print Final Output
print("\nFinal Output:")
print(res)


# Step 10: Display Graph Diagram (Jupyter Notebook only)
display(Image(finalGraph.get_graph().draw_mermaid_png()))
