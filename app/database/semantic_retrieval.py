
from sklearn.metrics.pairwise import cosine_similarity

from app.database.embedding_store import evidence_collection
from app.agents.embedding_model import embedding_model


def semantic_search(query: str, limit: int = 5):
    """
    Retrieve evidence using semantic similarity.
    """

    if not query or not query.strip():
        return []

    # Fetch evidence records having embeddings
    documents = list(
        evidence_collection.find(
            {"embedding": {"$exists": True}},
           {
    "_id": 1,
    "evidence_id": 1,
    "claim": 1,
    "supporting_text": 1,
    "source_title": 1,
    "source_url": 1,
    "confidence": 1,
    "embedding": 1
}
        )
    )

    if not documents:
        return []

    # Generate embedding for user query
    query_vector = embedding_model.encode([query])

    # Get stored evidence vectors
    evidence_vectors = [
        document["embedding"]
        for document in documents
    ]

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        query_vector,
        evidence_vectors
    )[0]

    # Rank evidence by similarity score
    ranked_results = sorted(
        zip(documents, similarity_scores),
        key=lambda item: float(item[1]),
        reverse=True
    )[:limit]

    results = []

    for document, score in ranked_results:
        document.pop("_id", None)
        document.pop("embedding", None)

        document["similarity_score"] = float(score)

        results.append(document)

    return results
