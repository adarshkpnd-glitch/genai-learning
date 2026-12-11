
from app.database.chunk_store import get_all_chunks
from app.agents.evidence_extractor import extract_evidence

chunks = get_all_chunks()

target = next(
    (
        chunk for chunk in chunks
        if chunk["chunk_index"] == 3
        and "pinecone" in chunk["source_title"].lower()
    ),
    None
)

if target is None:
    print("Chunk not found.")

else:
    content = target["content"]

    # Test only the cURL section
    start = content.find("# Search by meaning")
    end = content.find("Run the Database quickstart")

    if start == -1:
        print("cURL section not found.")

    else:
        test_content = content[start:end].strip()

        print("Testing isolated cURL content:")
        print(test_content)

        evidence_list = extract_evidence(
            source_title=target["source_title"],
            source_url=target["source_url"],
            chunk_content=test_content
        )

        print("\nEvidence extracted:", len(evidence_list))

        for item in evidence_list:
            print("\nClaim:", item.claim)
            print("Supporting text:", item.supporting_text)
