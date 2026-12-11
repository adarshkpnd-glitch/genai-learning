
from sentence_transformers import SentenceTransformer

# Load embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

embedding_model = SentenceTransformer(MODEL_NAME)


def generate_embedding(text: str) -> list[float]:
    """Convert text into a numerical vector."""

    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    embedding = embedding_model.encode(
        text,
        normalize_embeddings=True
    )

    return embedding.tolist()


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Convert multiple texts into numerical vectors."""

    if not texts:
        return []

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True
    )

    return embeddings.tolist()
