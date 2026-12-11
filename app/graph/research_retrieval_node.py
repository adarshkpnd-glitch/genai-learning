
from app.database.hybrid_retrieval import hybrid_search
from app.graph.state import ResearchState


def research_retrieval_node(state: ResearchState) -> dict:
    """
    Retrieve relevant evidence for the current subquestion.
    """

    subquestions = state["subquestions"]
    current_index = state["current_subquestion_index"]

    if current_index >= len(subquestions):
        return {
            "status": "retrieval_completed"
        }

    current_question = subquestions[current_index]

    print("\nResearch Retrieval Node Started...")
    print(f"Subquestion: {current_question}")

    try:
        results = hybrid_search(
            query=current_question,
            limit=5
        )

        existing_evidence = state.get("evidence", [])
        tagged_results = [
    {
        **item,
        "retrieved_for_subquestion": current_question
    }
    for item in results
]
        next_index = current_index + 1

        next_status = (
            "retrieval_completed"
            if next_index >= len(subquestions)
            else "retrieval_in_progress"
        )

        return {
            "evidence": existing_evidence + tagged_results,
            "current_subquestion_index": next_index,
            "processed_subquestions": state.get(
                "processed_subquestions", 0
            ) + 1,
            "status": next_status,
            "error": None
        }

    except Exception as error:
        return {
            "status": "retrieval_failed",
            "error": str(error)
        }
