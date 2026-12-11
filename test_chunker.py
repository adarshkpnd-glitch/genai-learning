from app.utils.text_chunker import split_text_into_chunks

sample_text = """
Qdrant is a vector database designed for vector similarity search.

It supports filtering and payload indexing for structured data.

Qdrant can be used in production RAG applications.
""" * 30

chunks = split_text_into_chunks(sample_text)

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}")
    print(chunk[:150])