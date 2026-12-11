
import numpy as np

from app.database.extracted_evidence_store import evidence_collection
from app.tools.embedding_generator import generate_embedding


def semantic_search(query: str, limit: int = 5):
    if not query or not query.strip():
        return []

    query_embedding = np.array(
        generate_embedding(query),
        dtype=np.float32
    )

    evidence_list = list(
        evidence_collection.find(
            {"embedding": {"$exists": True}},
            {"_id": 0}
        )
    )

    scored_results = []

    for evidence in evidence_list:
        stored_embedding = evidence.get("embedding")

        if not stored_embedding:
            continue

        evidence_vector = np.array(
            stored_embedding,
            dtype=np.float32
        )

        if evidence_vector.shape != query_embedding.shape:
            continue

        # Cosine similarity
        similarity = float(
            np.dot(query_embedding, evidence_vector)
            / (
                np.linalg.norm(query_embedding)
                * np.linalg.norm(evidence_vector)
            )
        )

        scored_results.append({
            **evidence,
            "similarity_score": similarity
        })

    scored_results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    return scored_results[:limit]
