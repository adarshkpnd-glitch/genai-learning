from app.database.processed_chunk_store import processed_collection

result = processed_collection.delete_one({
    "source_url": "https://example.com/test-progress",
    "chunk_index": 999
})

print("Dummy records deleted:", result.deleted_count)