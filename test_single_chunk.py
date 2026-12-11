
from app.database.chunk_store import get_all_chunks
from app.agents.evidence_extractor import extract_evidence
from app.database.extracted_evidence_store import save_evidence

chunks = get_all_chunks()

print("Total chunks:", len(chunks))

# Select first Chroma chunk
chroma_chunks = [
    chunk for chunk in chunks
    if "Chroma" in chunk["source_title"]
]

if not chroma_chunks:
    print("No Chroma chunks found!")

else:
    chunk = chroma_chunks[0]

    print("\nTesting source:", chunk["source_title"])
    print("Chunk index:", chunk["chunk_index"])

    # Step 1: Extract evidence
    evidence_list = extract_evidence(
        source_title=chunk["source_title"],
        source_url=chunk["source_url"],
        chunk_content=chunk["content"]
    )

    print("\nEvidence extracted:", len(evidence_list))

    # Step 2: Display evidence
    for item in evidence_list:
        print("\nClaim:", item.claim)
        print("Supporting text:", item.supporting_text)

    # Step 3: Save evidence in MongoDB
    saved_count = save_evidence(evidence_list)

    print("\nEvidence saved in MongoDB:", saved_count)
