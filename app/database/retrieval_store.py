
from app.database.evidence_store import database

# Existing evidence collection
evidence_collection = database["evidence"]



def initialize_retrieval_index():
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
        name="evidence_text_search",
    )
    print("Evidence text search index created successfully!")



def search_evidence(query: str, limit: int = 5):
    """
    Search relevant evidence using MongoDB keyword search.
    """

    if not query or not query.strip():
        return []

    results = evidence_collection.find(
        {
            "$text": {
                "$search": query
            }
        },
        {
            "_id": 0,
            "evidence_key": 0,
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
