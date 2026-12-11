
from app.tools.hybrid_retriever import hybrid_search


query = "Can Qdrant work without internet?"

results = hybrid_search(query, limit=5)

print("\nHybrid Search Results:\n")

for index, result in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Claim:", result["claim"])
    print("Source:", result["source_title"])
    print("RRF Score:", result["rrf_score"])
    print("Keyword Rank:", result["keyword_rank"])
    print("Semantic Rank:", result["semantic_rank"])
