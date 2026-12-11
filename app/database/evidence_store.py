
import os
from datetime import datetime, timezone

from pymongo import MongoClient, ASCENDING
from pymongo.errors import DuplicateKeyError

MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://127.0.0.1:27017"
)

MONGO_DB_NAME = os.getenv(
    "MONGO_DB_NAME",
    "evidence_research_agent"
)

client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)

database = client[MONGO_DB_NAME]

source_collection = database["source_documents"]


def initialize_database():
    """Check MongoDB connection and create indexes."""

    client.admin.command("ping")

    source_collection.create_index(
        [("source_url", ASCENDING)],
        unique=True
    )

    print("MongoDB connected successfully!")


def save_source_document(document):
    """Insert or update a source document."""

    data = document.model_dump(mode="json")

    data["updated_at"] = datetime.now(timezone.utc)

    source_collection.update_one(
        {"source_url": str(document.source_url)},
        {"$set": data},
        upsert=True
    )

    print(f"Saved: {document.source_title}")


def get_all_sources():
    """Fetch all stored source documents."""

    return list(
        source_collection.find(
            {},
            {"_id": 0}
        )
    )


def get_source_count():
    """Return total number of stored sources."""

    return source_collection.count_documents({})
