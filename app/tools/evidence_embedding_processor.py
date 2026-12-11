
from app.database.extracted_evidence_store import evidence_collection
from app.tools.embedding_generator import generate_embeddings


def process_evidence_embeddings():
    evidence_list = list(
        evidence_collection.find(
            {},
            {"_id": 1, "claim": 1}
        )
    )

    print("Total evidence found:", len(evidence_list))

    if not evidence_list:
        print("No evidence found.")
        return

    texts = [
    f"Claim: {item['claim']} Supporting text: {item.get('supporting_text', '')}"
    for item in evidence_list
]

    embeddings = generate_embeddings(texts)

    for evidence, embedding in zip(evidence_list, embeddings):
        evidence_collection.update_one(
            {"_id": evidence["_id"]},
            {
                "$set": {
                    "embedding": embedding,
                    "embedding_model": "all-MiniLM-L6-v2"
                }
            }
        )

    print("\nEmbedding processing completed!")
    print("Total embeddings saved:", len(embeddings))


if __name__ == "__main__":
    process_evidence_embeddings()
