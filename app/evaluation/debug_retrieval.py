
from app.database.retrieval_store import search_evidence
from app.database.semantic_retrieval import semantic_search

query = "What are the differences between cold and pinned memory tiers in Qdrant?"

print("\n========== KEYWORD SEARCH ==========")

keyword_results = search_evidence(query, limit=5)

for rank, result in enumerate(keyword_results, start=1):
    print(f"\nRank: {rank}")
    print(f"Claim: {result.get('claim')}")
    print(f"Evidence ID: {result.get('evidence_id')}")

print("\n========== SEMANTIC SEARCH ==========")

semantic_results = semantic_search(query, limit=5)

for rank, result in enumerate(semantic_results, start=1):
    print(f"\nRank: {rank}")
    print(f"Claim: {result.get('claim')}")
    print(f"Similarity: {result.get('similarity_score')}")
    print(f"Evidence ID: {result.get('evidence_id')}")
