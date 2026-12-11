
from app.llm import get_llm
from app.schemas.research import ResearchReport
from app.prompts.research_report_prompt import research_report_prompt
from app.graph.state import ResearchState


# Configure structured LLM output
llm = get_llm()

structured_llm = llm.with_structured_output(
    ResearchReport,
    method="json_schema",
    strict=True
)

# Create report generation chain
research_report_chain = (
    research_report_prompt | structured_llm
)


def report_generation_node(state: ResearchState) -> dict:
    """
    Generate a structured research report
    using relevant evaluated evidence.
    """

    evaluated_evidence = state.get(
        "relevance_evaluation", []
    )

    # Keep only evidence confirmed as relevant
    relevant_evidence = [
        item
        for item in evaluated_evidence
        if item.get("is_relevant") is True
    ]

    print("\nResearch Report Generation Started...")
    print(f"Relevant Evidence: {len(relevant_evidence)}")

    try:
        report = research_report_chain.invoke({
            "question": state.get("question", ""),
            "research_goal": state.get("research_goal", ""),
            "evidence": relevant_evidence
        })

        print("Research Report Generated Successfully!")

        return {
            "final_report": report.model_dump(),
            "status": "report_generated",
            "error": None
        }

    except Exception as error:
        print(f"Report Generation Failed: {error}")

        return {
            "status": "report_generation_failed",
            "error": str(error)
        }
