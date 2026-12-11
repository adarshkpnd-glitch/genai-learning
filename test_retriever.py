
from app.tools.evidence_retriever import search_evidence


query = "Qdrant offline vector search"

results = search_evidence(query, limit=5)

print("\nTotal results:", len(results))

for index, evidence in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Claim:", evidence["claim"])
    print("Supporting Text:", evidence["supporting_text"])
    print("Source:", evidence["source_title"])
    print("Score:", evidence["score"])
