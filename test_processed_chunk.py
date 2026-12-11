
from app.database.processed_chunk_store import (
    mark_chunk_completed,
    is_chunk_completed
)

source_url = "https://example.com/test-document"
chunk_index = 999
content_hash = "test_hash_123"
prompt_version = "v2"

# Mark chunk as completed
mark_chunk_completed(
    source_url=source_url,
    chunk_index=chunk_index,
    content_hash=content_hash,
    prompt_version=prompt_version
)

# Test same content and same prompt
result_1 = is_chunk_completed(
    source_url,
    chunk_index,
    content_hash,
    prompt_version
)

# Test changed prompt
result_2 = is_chunk_completed(
    source_url,
    chunk_index,
    content_hash,
    "v3"
)

# Test changed content
result_3 = is_chunk_completed(
    source_url,
    chunk_index,
    "different_hash",
    prompt_version
)

print("Same content + same prompt:", result_1)
print("Same content + new prompt:", result_2)
print("New content + same prompt:", result_3)
