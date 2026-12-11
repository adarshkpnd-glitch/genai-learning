
from app.database.extracted_evidence_store import evidence_collection


def initialize_evidence_search():
    """Create or reuse the existing MongoDB text index."""

    evidence_collection.create_index(
        [
            ("claim", "text"),
            ("supporting_text", "text"),
            ("source_title", "text")
        ],
        weights={
            "claim": 5,
            "supporting_text": 3,
            "source_title": 1
        },
        name="evidence_text_search"
    )


def search_evidence(query: str, limit: int = 5):
    """Search relevant evidence using MongoDB text search."""

    if not query or not query.strip():
        return []

    initialize_evidence_search()

    results = evidence_collection.find(
        {
            "$text": {
                "$search": query
            }
        },
        {
            "_id": 0,
            "score": {
                "$meta": "textScore"
            }
        }
    ).sort(
        [
            ("score", {"$meta": "textScore"})
        ]
    ).limit(limit)

    return list(results)
