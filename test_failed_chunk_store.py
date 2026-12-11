
from app.database.failed_chunk_store import (
    save_failed_chunk,
    get_all_failed_chunks,
    get_failed_chunk_count,
    delete_failed_chunk
)

test_url = "https://example.com/test-failed-chunk"
test_index = 999

# 1. Save dummy failed chunk
save_failed_chunk(
    source_title="Test Source",
    source_url=test_url,
    chunk_index=test_index,
    error="Test error for validation"
)

print("Failed count:", get_failed_chunk_count())

# 2. Verify saved record
records = get_all_failed_chunks()

for record in records:
    if record["source_url"] == test_url:
        print("Record found:", record)

# 3. Delete dummy record
result = delete_failed_chunk(test_url, test_index)

print("Deleted records:", result.deleted_count)
