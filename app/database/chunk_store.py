
import hashlib
from datetime import datetime, timezone

from app.database.evidence_store import database


chunk_collection = database["document_chunks"]


def save_document_chunks(source_title, source_url, chunks):
    """Save chunks belonging to a source document."""

    source_url = str(source_url)

    # Remove old chunks for this source before saving updated chunks
    chunk_collection.delete_many({
        "source_url": source_url
    })

    documents = []

    for index, chunk in enumerate(chunks):

        chunk_hash = hashlib.sha256(
            chunk.encode("utf-8")
        ).hexdigest()

        documents.append({
            "source_title": source_title,
            "source_url": source_url,
            "chunk_index": index,
            "content": chunk,
            "content_hash": chunk_hash,
            "created_at": datetime.now(timezone.utc)
        })

    if documents:
        chunk_collection.insert_many(documents)

    print(f"Saved {len(documents)} chunks for {source_title}")

    return len(documents)


def get_all_chunks():
    """Fetch all saved chunks."""

    return list(
        chunk_collection.find({}, {"_id": 0})
    )


def get_chunk_count():
    """Return total number of saved chunks."""

    return chunk_collection.count_documents({})
