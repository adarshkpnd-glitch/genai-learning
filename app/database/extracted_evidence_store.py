
import hashlib

from app.database.evidence_store import database


evidence_collection = database["evidence"]


def initialize_evidence_collection():
    evidence_collection.create_index(
        "evidence_key",
        unique=True
    )


def save_evidence(evidence_list, prompt_version: str):

    initialize_evidence_collection()

    saved_count = 0

    for evidence in evidence_list:

        data = evidence.model_dump(mode="json")

        # Add extraction prompt version
        data["prompt_version"] = prompt_version

        # Stable key prevents duplicate records on reruns
        unique_string = (
            f"{data['source_url']}|"
            f"{data['claim']}|"
            f"{data['supporting_text']}"
        )

        evidence_key = hashlib.sha256(
            unique_string.encode("utf-8")
        ).hexdigest()

        data["evidence_key"] = evidence_key

        evidence_collection.update_one(
            {"evidence_key": evidence_key},
            {"$set": data},
            upsert=True
        )

        saved_count += 1

    return saved_count


def get_all_evidence():

    return list(
        evidence_collection.find({}, {"_id": 0})
    )


def get_evidence_count():

    return evidence_collection.count_documents({})
