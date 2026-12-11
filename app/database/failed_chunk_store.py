
from datetime import datetime, timezone
from pymongo import ASCENDING

from app.database.evidence_store import database


failed_collection = database["failed_chunks"]


def initialize_failed_collection():
    failed_collection.create_index(
        [
            ("source_url", ASCENDING),
            ("chunk_index", ASCENDING)
        ],
        unique=True
    )


def save_failed_chunk(
    source_title: str,
    source_url: str,
    chunk_index: int,
    error: str
):
    initialize_failed_collection()

    failed_collection.update_one(
        {
            "source_url": str(source_url),
            "chunk_index": chunk_index
        },
        {
            "$set": {
                "source_title": source_title,
                "error": error,
                "status": "failed",
                "failed_at": datetime.now(timezone.utc)
            }
        },
        upsert=True
    )


def get_all_failed_chunks():
    return list(
        failed_collection.find({}, {"_id": 0})
    )


def get_failed_chunk_count():
    return failed_collection.count_documents(
        {"status": "failed"}
    )


def delete_failed_chunk(source_url: str, chunk_index: int):
    return failed_collection.delete_one({
        "source_url": str(source_url),
        "chunk_index": chunk_index
    })
