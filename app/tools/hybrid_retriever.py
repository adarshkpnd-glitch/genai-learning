
from app.tools.evidence_retriever import search_evidence
from app.tools.semantic_retriever import semantic_search


def get_evidence_key(evidence):
    return evidence.get(
        "evidence_key",
        f"{evidence.get('source_url')}|"
        f"{evidence.get('claim')}|"
        f"{evidence.get('supporting_text')}"
    )


def hybrid_search(query: str, limit: int = 5, k: int = 60):
    if not query or not query.strip():
        return []

    candidate_limit = max(limit * 3, 10)

    keyword_results = search_evidence(
        query,
        limit=candidate_limit
    )

    semantic_results = semantic_search(
        query,
        limit=candidate_limit
    )

    combined = {}

    # Keyword search ranking
    for rank, evidence in enumerate(keyword_results, start=1):
        key = get_evidence_key(evidence)

        if key not in combined:
            combined[key] = {
                **evidence,
                "rrf_score": 0.0,
                "keyword_rank": None,
                "semantic_rank": None
            }

        combined[key]["rrf_score"] += 1 / (k + rank)
        combined[key]["keyword_rank"] = rank

    # Semantic search ranking
    for rank, evidence in enumerate(semantic_results, start=1):
        key = get_evidence_key(evidence)

        if key not in combined:
            combined[key] = {
                **evidence,
                "rrf_score": 0.0,
                "keyword_rank": None,
                "semantic_rank": None
            }

        combined[key]["rrf_score"] += 1 / (k + rank)
        combined[key]["semantic_rank"] = rank

    results = list(combined.values())

    results.sort(
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return results[:limit]
