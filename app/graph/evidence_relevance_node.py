
from app.llm import get_llm
from app.schemas.research import EvidenceRelevance
from app.prompts.evidence_relevance_prompt import evidence_relevance_prompt
from app.graph.state import ResearchState


# Get configured LLM
llm = get_llm()

# Force structured output
structured_llm = llm.with_structured_output(
    EvidenceRelevance,
    method="json_schema",
    strict=True
)

# Create evaluator chain
evidence_relevance_chain = (
    evidence_relevance_prompt | structured_llm
)


def evidence_relevance_node(state: ResearchState) -> dict:
    """
    Evaluate the relevance of filtered evidence.
    """

    filtered_evidence = state.get("filtered_evidence", [])

    evaluated_results = []
    relevant_count = 0
    rejected_count = 0

    print("\nEvidence Relevance Evaluation Started...")

    for item in filtered_evidence:

        subquestion = item.get(
            "retrieved_for_subquestion", ""
        )

        try:
            evaluation = evidence_relevance_chain.invoke({
                "subquestion": subquestion,
                "claim": item.get("claim", ""),
                "supporting_text": item.get("supporting_text", "")
            })

            evaluated_item = {
                **item,
                "relevance_score": evaluation.relevance_score,
                "is_relevant": evaluation.is_relevant,
                "relevance_reason": evaluation.reason
            }

            evaluated_results.append(evaluated_item)

            if evaluation.is_relevant:
                relevant_count += 1
            else:
                rejected_count += 1

        except Exception as error:
            print(
                f"Evaluation failed for "
                f"{item.get('evidence_id')}: {error}"
            )

            # Preserve evidence if evaluation fails
            evaluated_results.append({
                **item,
                "relevance_score": None,
                "is_relevant": None,
                "relevance_reason": f"Evaluation failed: {error}"
            })

    print(f"Total Evaluated: {len(evaluated_results)}")
    print(f"Relevant: {relevant_count}")
    print(f"Not Relevant: {rejected_count}")

    return {
        "relevance_evaluation": evaluated_results,
        "status": "relevance_evaluation_completed"
    }
