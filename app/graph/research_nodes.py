
from app.agents.research_planner import create_research_plan
from app.graph.state import ResearchState


def research_planner_node(state: ResearchState) -> dict:
    """
    LangGraph node that generates a research plan
    and updates the workflow state.
    """

    question = state["question"]

    print("\nResearch Planner Node Started...")
    print(f"Research Question: {question}")

    try:
        plan = create_research_plan(question)

        print("\nResearch Plan Generated Successfully!")
        print(f"Subquestions: {len(plan.subquestions)}")

        return {
            "subquestions": plan.subquestions,
            "research_goal": plan.research_goal,
            "current_subquestion_index": 0,
            "status": "planning_completed",
            "error": None
        }

    except Exception as error:
        return {
            "status": "planning_failed",
            "error": str(error)
        }
