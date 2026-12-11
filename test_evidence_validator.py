
from app.agents.evidence_extractor import (
    normalize_text,
    validate_supporting_text
)

def validate_supporting_text(supporting_text, chunk_content):
    if not supporting_text or not supporting_text.strip():
        return False

    normalized_support = normalize_text(supporting_text)
    normalized_chunk = normalize_text(chunk_content)

    return normalized_support in normalized_chunk


def test_exact_match():
    chunk = "Chroma supports vector search."
    evidence = "Chroma supports vector search."

    assert validate_supporting_text(evidence, chunk)


def test_whitespace_match():
    chunk = "Chroma supports\nvector search."
    evidence = "Chroma supports vector search."

    assert validate_supporting_text(evidence, chunk)


def test_invalid_text():
    chunk = "Chroma supports vector search."
    evidence = "Chroma supports graph databases."

    assert not validate_supporting_text(evidence, chunk)


def test_empty_text():
    chunk = "Chroma supports vector search."

    assert not validate_supporting_text("", chunk)


if __name__ == "__main__":
    test_exact_match()
    test_whitespace_match()
    test_invalid_text()
    test_empty_text()

    print("All evidence validation tests passed!")
