
from pathlib import Path
from dotenv import load_dotenv
import os

from langchain_voyageai import VoyageAIEmbeddings
from langchain_chroma import Chroma

# Load .env from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

if not os.getenv("VOYAGE_API_KEY"):
    raise ValueError("VOYAGE_API_KEY not found in .env")

documents = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Python is a programming language popular for data science",
    "India won the cricket world cup in 2011",
    "AI models can understand and generate human language"
]

embeddings = VoyageAIEmbeddings(
    model="voyage-4-lite"
)

vectors = embeddings.embed_documents(documents)

print("Total documents:", len(vectors))
print("Embedding vector length:", len(vectors[0]))
print("First vector sample:", vectors[0][:5])


vector_store = Chroma.from_texts(
    texts=documents,
    embedding=embeddings,
    persist_directory="chroma_db"
)

query = "Data science programming language"

retrieved_docs = vector_store.similarity_search(query=query, k=2)
print("Retrieved documents:")
for doc in retrieved_docs:
    print("-", doc.page_content)
