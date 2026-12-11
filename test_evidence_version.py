
from app.database.extracted_evidence_store import (
    evidence_collection,
    save_evidence,
    get_evidence_count
)

from app.schemas.evidence import Evidence


# Create dummy evidence
dummy_evidence = Evidence(
    evidence_id="test-evidence-version-001",
    source_title="Test Document",
    source_url="https://example.com/test-version-document",
    claim="This is a test claim for prompt version tracking.",
    supporting_text="This is the exact supporting text for testing.",
    evidence_type="context",
    confidence=0.95
)

print("Before saving:", get_evidence_count())

# Save with prompt version v2
saved_count = save_evidence(
    [dummy_evidence],
    prompt_version="v2"
)

print("Saved count:", saved_count)

# Verify MongoDB record
record = evidence_collection.find_one({
    "evidence_id": "test-evidence-version-001"
})

if record:
    print("Prompt version:", record.get("prompt_version"))
    print("Claim:", record.get("claim"))
else:
    print("Test evidence not found!")

print("After saving:", get_evidence_count())
