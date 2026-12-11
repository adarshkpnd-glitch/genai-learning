
from sentence_transformers import SentenceTransformer

# Load the embedding model
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def generate_embedding(text: str) -> list[float]:
    """
    Convert text into a numerical embedding vector.
    """

    if not text or not text.strip():
        raise ValueError("Text cannot be empty")

    embedding = embedding_model.encode(text)

    return embedding.tolist()
