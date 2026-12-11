
from app.tools.semantic_retriever import semantic_search


query = "What vector database features are useful for mobile devices?"
results = semantic_search(query, limit=5)

print("\nQuery:", query)
print("Total results:", len(results))

for index, evidence in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Claim:", evidence["claim"])
    print("Supporting:", evidence["supporting_text"])
    print("Source:", evidence["source_title"])
    print("Similarity:", round(evidence["similarity_score"], 4))
