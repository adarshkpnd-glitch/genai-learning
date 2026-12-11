
from app.agents.evidence_extractor import validate_evidence_quality

test_cases = [
    (
        "Qdrant is an AI-native vector search engine.",
        "Qdrant is an AI-native vector search and a semantic search engine.",
        True
    ),
    (
        "Qdrant Edge is built for robots and mobile devices.",
        "Built for robots, kiosks, mobile devices, and any environment requiring offline-capable AI search.",
        False
    ),
    (
        "Qdrant can extract information from unstructured data.",
        "You can use it to extract meaningful information from unstructured data.",
        False
    ),
    (
        "Qdrant allows users to create collections.",
        "Create collections, manage vectors, payloads, and storage.",
        False
    ),
    (
        "Qdrant Edge is a lightweight embedded vector search engine.",
        "Qdrant Edge is a lightweight, embedded vector search engine for in-process retrieval.",
        True
    ),
    (
        "Qdrant supports indexing and quantization.",
        "Learn about indexing, quantization, and multitenancy.",
        False
    ),
    (
    "Qdrant supports GPU acceleration.",
    "Qdrant is an AI-native vector search and a semantic search engine.",
    False
),

    (
        "Qdrant supports semantic search and GPU acceleration.",
        "Qdrant is an AI-native vector search and a semantic search engine.",
        False
    ),
    (
        "Qdrant Edge can operate without internet connectivity.",
        "Qdrant Edge requires no network connection.",
        True
    ),
    (
        "Qdrant provides semantic search capabilities.",
        "Qdrant is an AI-native vector search and a semantic search engine.",
        True
    )

]

for index, (claim, support, expected) in enumerate(test_cases, 1):
    actual, reason = validate_evidence_quality(claim, support)

    status = "PASS" if actual == expected else "FAIL"

    print(f"\nTest {index}: {status}")
    print(f"Expected: {expected}, Actual: {actual}")
    print(f"Reason: {reason}")
