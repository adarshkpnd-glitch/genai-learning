
from datetime import datetime, timezone

from app.database.evidence_store import database
from app.agents.embedding_model import embedding_model


# Existing evidence collection
evidence_collection = database["evidence"]


def generate_and_store_embeddings(batch_size: int = 32):
    """
    Generate embeddings for evidence records
    and store them in MongoDB.
    """

    documents = list(
        evidence_collection.find(
            {"embedding": {"$exists": False}},
            {
                "_id": 1,
                "claim": 1,
                "supporting_text": 1
            }
        )
    )

    total = len(documents)

    if total == 0:
        print("All evidence records already have embeddings!")
        return

    print(f"Evidence records pending: {total}")

    for start in range(0, total, batch_size):

        batch = documents[start:start + batch_size]

        texts = [
            f"{doc.get('claim', '')}\n{doc.get('supporting_text', '')}"
            for doc in batch
        ]

        # Generate 384-dimensional vectors
        embeddings = embedding_model.encode(
            texts,
            show_progress_bar=False
        )

        for doc, vector in zip(batch, embeddings):

            evidence_collection.update_one(
                {"_id": doc["_id"]},
                {
                    "$set": {
                        "embedding": vector.tolist(),
                        "embedding_model": "all-MiniLM-L6-v2",
                        "embedding_dimensions": len(vector),
                        "embedding_updated_at": datetime.now(timezone.utc)
                    }
                }
            )

        print(
            f"Processed: {min(start + batch_size, total)}/{total}"
        )

    print("All evidence embeddings stored successfully!")


def get_embedding_count():
    return evidence_collection.count_documents(
        {"embedding": {"$exists": True}}
    )
