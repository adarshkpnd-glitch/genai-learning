
from app.database.chunk_store import get_all_chunks

chunks = get_all_chunks()

target = next(
    (
        chunk for chunk in chunks
        if chunk["chunk_index"] == 3
        and "pinecone" in chunk["source_title"].lower()
    ),
    None
)

if target:
    print("Source:", target["source_title"])
    print("Chunk index:", target["chunk_index"])
    print("\nChunk content:\n")
    print(target["content"])
    print("\nContent length:", len(target["content"]))
else:
    print("Target chunk not found.")
