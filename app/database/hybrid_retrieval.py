
from app.database.retrieval_store import search_evidence
from app.database.semantic_retrieval import semantic_search


def hybrid_search(
    query: str,
    limit: int = 5,
    rrf_k: int = 60,
    candidate_limit: int = 10
):
    if not query or not query.strip():
        return []

    if candidate_limit <= 0:
        raise ValueError("candidate_limit must be greater than 0")

    # Step 1: Run both retrieval methods
    keyword_results = search_evidence(
        query,
        limit=candidate_limit
    )

    semantic_results = semantic_search(
        query,
        limit=candidate_limit
    )

    # Step 2: RRF configuration
    scores = {}
    documents = {}

    # Step 3: Combine keyword rankings
    for rank, document in enumerate(keyword_results, start=1):
        evidence_id = document["evidence_id"]

        scores[evidence_id] = scores.get(evidence_id, 0) + (
            1 / (rrf_k + rank)
        )

        clean_document = {
            key: value
            for key, value in document.items()
            if key not in ["embedding", "score"]
        }

        documents[evidence_id] = clean_document

    # Step 4: Combine semantic rankings
    for rank, document in enumerate(semantic_results, start=1):
        evidence_id = document["evidence_id"]

        scores[evidence_id] = scores.get(evidence_id, 0) + (
            1 / (rrf_k + rank)
        )

        clean_document = {
            key: value
            for key, value in document.items()
            if key not in ["embedding", "score"]
        }

        documents[evidence_id] = clean_document

    # Step 5: Sort by combined RRF score
    ranked_results = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # Step 6: Return final results
    final_results = []

    for evidence_id, score in ranked_results[:limit]:
        document = documents[evidence_id].copy()
        document["rrf_score"] = score
        final_results.append(document)

    return final_results
