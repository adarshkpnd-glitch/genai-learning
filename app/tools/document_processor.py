
from app.database.evidence_store import get_all_sources
from app.database.chunk_store import save_document_chunks
from app.utils.text_chunker import split_text_into_chunks


def process_documents():

    documents = get_all_sources()

    print("Total documents found:", len(documents))

    total_chunks = 0

    for document in documents:

        title = document["source_title"]
        content = document["content"]
        source_url = document["source_url"]

        chunks = split_text_into_chunks(content)

        print(f"\nSource: {title}")
        print("Total chunks:", len(chunks))

        saved_count = save_document_chunks(
            source_title=title,
            source_url=source_url,
            chunks=chunks
        )

        total_chunks += saved_count

    print("\nProcessing completed!")
    print("Total chunks saved:", total_chunks)


if __name__ == "__main__":
    process_documents()
