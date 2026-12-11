
from langgraph.graph import StateGraph, START, END

from app.graph.state import ResearchState
from app.graph.research_nodes import research_planner_node
from app.graph.research_retrieval_node import research_retrieval_node
from app.graph.evidence_filter_node import evidence_filter_node
from app.graph.evidence_relevance_node import evidence_relevance_node
from app.graph.report_generation_node import report_generation_node


def route_after_retrieval(state: ResearchState) -> str:

    if state.get("status") == "retrieval_failed":
        return "end"

    if state["current_subquestion_index"] < len(state["subquestions"]):
        return "continue"

    return "filter"


def build_research_graph():

    graph = StateGraph(ResearchState)

    # Register nodes
    graph.add_node("research_planner", research_planner_node)
    graph.add_node("research_retrieval", research_retrieval_node)
    graph.add_node("evidence_filter", evidence_filter_node)
    graph.add_node("evidence_relevance", evidence_relevance_node)
    graph.add_node("report_generation", report_generation_node)

    # Initial workflow
    graph.add_edge(START, "research_planner")
    graph.add_edge("research_planner", "research_retrieval")

    # Retrieval loop
    graph.add_conditional_edges(
        "research_retrieval",
        route_after_retrieval,
        {
            "continue": "research_retrieval",
            "filter": "evidence_filter",
            "end": END
        }
    )

    # Filtering followed by relevance evaluation
    graph.add_edge("evidence_filter", "evidence_relevance")

    # Finish after evaluation
    graph.add_edge("evidence_relevance", "report_generation")
    graph.add_edge("report_generation", END)

    return graph.compile()


research_graph = build_research_graph()
