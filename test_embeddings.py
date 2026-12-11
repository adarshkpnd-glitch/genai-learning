
from app.tools.embedding_generator import generate_embedding

text = "Qdrant supports offline vector search."

vector = generate_embedding(text)

print("Original text:", text)
print("Vector dimensions:", len(vector))
print("First 10 vector values:", vector[:10])
