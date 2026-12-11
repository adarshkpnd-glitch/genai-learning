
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
    """

    results = hybrid_search(
        query=query,
        limit=min(max(limit, 1), 10)
    )

    clean_results = []

    for item in results:
        clean_results.append({
            "claim": item.get("claim"),
            "supporting_text": item.get("supporting_text"),
            "source_title": item.get("source_title"),
            "source_url": item.get("source_url"),
            "confidence": item.get("confidence"),
            "evidence_type": item.get("evidence_type"),
            "published_date": item.get("published_date"),
            "rrf_score": item.get("rrf_score")
        })

    return json.dumps(
        clean_results,
        default=str,
        ensure_ascii=False
    )
