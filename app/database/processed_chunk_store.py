
from datetime import datetime, timezone

from pymongo import ASCENDING

from app.database.evidence_store import database


processed_collection = database["processed_chunks"]


def initialize_processed_collection():
    processed_collection.create_index(
        [
            ("source_url", ASCENDING),
            ("chunk_index", ASCENDING)
        ],
        unique=True
    )


def mark_chunk_completed(
    source_url: str,
    chunk_index: int,
    content_hash: str,
    prompt_version: str
):
    initialize_processed_collection()

    processed_collection.update_one(
        {
            "source_url": str(source_url),
            "chunk_index": chunk_index
        },
        {
            "$set": {
                "status": "completed",
                "content_hash": content_hash,
                "prompt_version": prompt_version,
                "processed_at": datetime.now(timezone.utc)
            }
        },
        upsert=True
    )


def is_chunk_completed(
    source_url: str,
    chunk_index: int,
    content_hash: str,
    prompt_version: str
) -> bool:

    record = processed_collection.find_one({
        "source_url": str(source_url),
        "chunk_index": chunk_index,
        "content_hash": content_hash,
        "prompt_version": prompt_version,
        "status": "completed"
    })

    return record is not None


def get_completed_chunk_count() -> int:
    return processed_collection.count_documents({
        "status": "completed"
    })
