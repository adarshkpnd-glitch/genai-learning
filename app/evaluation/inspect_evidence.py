
from collections import defaultdict

from app.database.evidence_store import database

collection = database["evidence"]

documents = collection.find(
    {},
    {
        "_id": 0,
        "evidence_id": 1,
        "claim": 1,
        "source_title": 1
    }
).sort("source_title", 1)

source_groups = defaultdict(list)

for document in documents:
    source_title = document.get("source_title", "Unknown")
    source_groups[source_title].append(document)

print("\n========== EVIDENCE BY SOURCE ==========")

for source_title, evidence_list in source_groups.items():
    print(f"\nSOURCE: {source_title}")
    print(f"Total evidence: {len(evidence_list)}")

    for evidence in evidence_list[:5]:
        print(f"\nID: {evidence.get('evidence_id')}")
        print(f"Claim: {evidence.get('claim')}")
