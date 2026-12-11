from app.agents.evidence_extractor import extract_evidence

chunk_content = """
Qdrant supports quantization to reduce memory usage
during vector search. Quantized vectors allow Qdrant
to score most candidates using a compressed representation.
The original vectors can then be read from disk to
rescore the top results.

Qdrant stores all data in the /qdrant/storage
directory by default.
"""

evidence = extract_evidence(
    source_title="Qdrant Memory Optimization",
    source_url="https://qdrant.tech/documentation/",
    chunk_content=chunk_content
)

print("\n========== EXTRACTION RESULT ==========")

for index, item in enumerate(evidence, start=1):
    print(f"\nEvidence {index}")
    print("Claim:", item.claim)
    print("Supporting Text:", item.supporting_text)
    print("Confidence:", item.confidence)

print("\nTotal Evidence:", len(evidence))