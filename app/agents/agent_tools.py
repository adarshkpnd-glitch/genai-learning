
import json

from langchain_core.tools import tool
from app.tools.hybrid_retriever import hybrid_search


@tool
def search_research_evidence(
    query: str,
    limit: int = 5
) -> str:
    """
    Search research evidence using hybrid keyword
    and semantic retrieval.

    Use this tool when research evidence is needed
    to answer a research question or subquestion.

    Args:
        query: Research topic or question.
        limit: Maximum number of evidence results.
    """

    results = hybrid_search(
        query=query,
        limit=min(max(limit, 1), 10)
    )

    return json.dumps(
        results,
        default=str,
        ensure_ascii=False
    )
