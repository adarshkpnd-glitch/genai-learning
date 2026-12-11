
import hashlib

from datetime import datetime, timezone

from app.tools.source_registry import load_approved_sources
from app.tools.web_fetcher import fetch_html
from app.tools.content_extractor import extract_content

from app.database.evidence_store import (
    initialize_database,
    save_source_document,
    get_all_sources
)

from app.schemas.source_document import SourceDocument


def collect_source(url: str):

    print(f"\nCollecting: {url}")


    # Step 1: Fetch HTML

    html = fetch_html(url)


    # Step 2: Extract readable content

    extracted = extract_content(html)


    # Step 3: Generate content hash

    content_hash = hashlib.sha256(
        extracted["content"].encode("utf-8")
    ).hexdigest()


    # Step 4: Create structured document

    document = SourceDocument(

        source_title=extracted["title"],

        source_url=url,

        content=extracted["content"],

        content_hash=content_hash,

        fetched_at=datetime.now(
            timezone.utc
        ).isoformat()

    )


    # Step 5: Save in SQLite

    save_source_document(document)


    print("Successfully collected:", document.source_title)

    print("Content length:", len(document.content))

    print("Content hash:", document.content_hash[:16])


    return document


def run_collection():

    initialize_database()

    sources = load_approved_sources()

    for source in sources:

        if not source["approved"]:
            continue

        try:

            collect_source(source["base_url"])

        except Exception as error:

            print(
                f"Failed to collect {source['name']}: {error}"
            )


    print("\nCollection completed!")

    records = get_all_sources()

    print("Total saved documents:", len(records))


if __name__ == "__main__":

    run_collection()
