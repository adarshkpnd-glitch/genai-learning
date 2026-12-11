
from app.database.chunk_store import get_all_chunks
from app.agents.evidence_extractor import extract_evidence

chunks = get_all_chunks()

print("Total chunks:", len(chunks))

if not chunks:
    print("No chunks found in MongoDB")
else:
    chunk = chunks[0]

    evidence_list = extract_evidence(
        source_title=chunk["source_title"],
        source_url=chunk["source_url"],
        chunk_content=chunk["content"]
    )

    print("\nExtracted evidence count:", len(evidence_list))

    for index, evidence in enumerate(evidence_list, start=1):
        print(f"\nEvidence {index}")
        print("Claim:", evidence.claim)
        print("Supporting text:", evidence.supporting_text)
        print("Confidence:", evidence.confidence)
