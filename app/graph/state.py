
from typing import TypedDict, List, Optional


class ResearchState(TypedDict):
    # Original question provided by the user
    question: str

    # Generated research plan
    subquestions: List[str]
    research_goal: str

    # Research execution data
    current_subquestion_index: int
    processed_subquestions: int
    evidence: List[dict]

    # Evidence remaining after filtering
    filtered_evidence: List[dict]

    # Evidence relevance evaluation results
    relevance_evaluation: List[dict]

    # Final generated research report
    final_report: Optional[dict]

    # Workflow status
    status: str
    error: Optional[str]
