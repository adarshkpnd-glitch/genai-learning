
import time
import hashlib

from app.database.chunk_store import get_all_chunks
from app.database.extracted_evidence_store import save_evidence

from app.database.processed_chunk_store import (
    initialize_processed_collection,
    mark_chunk_completed,
    is_chunk_completed,
    get_completed_chunk_count
)

from app.database.failed_chunk_store import (
    initialize_failed_collection,
    save_failed_chunk,
    get_failed_chunk_count,
    delete_failed_chunk
)

from app.agents.evidence_extractor import (
    extract_evidence,
    EvidenceValidationError
)


# Processing configuration
BATCH_SIZE = 5
BATCH_DELAY = 10

# Increment this whenever the extraction prompt changes
EVIDENCE_PROMPT_VERSION = "v6"


def get_chunk_hash(chunk: dict) -> str:
    """
    Return existing chunk hash.
    Generate one if hash is missing.
    """
    content_hash = chunk.get("content_hash")

    if content_hash:
        return content_hash

    content = chunk["content"]

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def is_rate_limit_error(error: Exception) -> bool:
    error_text = str(error).lower()

    rate_limit_keywords = [
        "429",
        "rate limit",
        "rate_limit",
        "tokens per day",
        "tokens per minute",
        "requests per minute",
        "quota exceeded",
        "resource exhausted"
    ]

    return any(
        keyword in error_text
        for keyword in rate_limit_keywords
    )


def process_all_chunks():

    initialize_processed_collection()
    initialize_failed_collection()

    all_chunks = get_all_chunks()

    # Select only chunks that need processing
    chunks = []

    for chunk in all_chunks:

        source_url = str(chunk["source_url"])
        chunk_index = chunk["chunk_index"]
        content_hash = get_chunk_hash(chunk)

        if not is_chunk_completed(
            source_url,
            chunk_index,
            content_hash,
            EVIDENCE_PROMPT_VERSION
        ):
            chunks.append(chunk)

    # Process maximum 5 pending chunks per run
    chunks = chunks[:1]

    print("Total pending chunks selected:", len(chunks))
    print("Already completed:", get_completed_chunk_count())
    print("Previously failed:", get_failed_chunk_count())
    print("Current prompt version:", EVIDENCE_PROMPT_VERSION)

    total_extracted = 0
    total_saved = 0
    failed_chunks = []
    stop_processing = False

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        print(
            f"\n========== BATCH "
            f"{start // BATCH_SIZE + 1} =========="
        )

        for chunk in batch:

            source_url = str(chunk["source_url"])
            chunk_index = chunk["chunk_index"]
            source_title = chunk["source_title"]
            content_hash = get_chunk_hash(chunk)

            print("\nProcessing chunk:", chunk_index)
            print("Source:", source_title)

            try:

                # Step 1: Extract evidence using LLM
                evidence_list = extract_evidence(
                    source_title=source_title,
                    source_url=source_url,
                    chunk_content=chunk["content"]
                )

                # Step 2: Save extracted evidence
                saved_count = save_evidence(
                    evidence_list,
                    prompt_version=EVIDENCE_PROMPT_VERSION
                )

                # Step 3: Mark chunk completed
                mark_chunk_completed(
                    source_url=source_url,
                    chunk_index=chunk_index,
                    content_hash=content_hash,
                    prompt_version=EVIDENCE_PROMPT_VERSION
                )

                # Step 4: Remove previous failed record
                delete_failed_chunk(
                    source_url,
                    chunk_index
                )

                total_extracted += len(evidence_list)
                total_saved += saved_count

                print("Evidence extracted:", len(evidence_list))
                print("Evidence saved:", saved_count)
                print("Content hash:", content_hash)
                print("Prompt version:", EVIDENCE_PROMPT_VERSION)
                print("Chunk marked completed.")

            except Exception as error:

                error_text = str(error)

                print("Error processing chunk:", error_text)

                # Step 1: Save valid evidence from validation errors
                if isinstance(error, EvidenceValidationError):

                    valid_evidence = error.valid_evidence

                    if valid_evidence:

                        try:

                            saved_count = save_evidence(
                                valid_evidence,
                                prompt_version=EVIDENCE_PROMPT_VERSION
                            )

                            total_extracted += len(valid_evidence)
                            total_saved += saved_count

                            print(
                                "Partial valid evidence extracted:",
                                len(valid_evidence)
                            )

                            print(
                                "Partial evidence saved:",
                                saved_count
                            )

                        except Exception as save_error:

                            print(
                                "Could not save partial evidence:",
                                save_error
                            )

                # Step 2: Keep chunk failed for future retry
                failed_chunks.append({
                    "source": source_title,
                    "source_url": source_url,
                    "chunk_index": chunk_index,
                    "error": error_text
                })

                try:

                    save_failed_chunk(
                        source_title=source_title,
                        source_url=source_url,
                        chunk_index=chunk_index,
                        error=error_text
                    )

                    print("Failed chunk saved in MongoDB.")

                except Exception as save_error:

                    print(
                        "Could not save failed chunk:",
                        save_error
                    )

                # Step 3: Stop safely if rate limit occurs
                if is_rate_limit_error(error):

                    print("\nGroq rate limit detected.")
                    print("Processing stopped safely.")

                    stop_processing = True
                    break

            # Continue with the next chunk

        print("\nBatch completed.")

        print("Extracted in this run:", total_extracted)
        print("Saved in this run:", total_saved)

        print(
            "Completed chunks in MongoDB:",
            get_completed_chunk_count()
        )

        print(
            "Failed chunks in MongoDB:",
            get_failed_chunk_count()
        )

        if stop_processing:
            break

        if start + BATCH_SIZE < len(chunks):

            print(
                f"\nWaiting {BATCH_DELAY} seconds "
                "before next batch..."
            )

            time.sleep(BATCH_DELAY)

    # Final processing report
    print("\n========== FINAL SUMMARY ==========")

    print("Total chunks selected:", len(chunks))
    print("Evidence extracted:", total_extracted)
    print("Evidence saved:", total_saved)
    print("Failed chunks in this run:", len(failed_chunks))

    print(
        "Total completed in MongoDB:",
        get_completed_chunk_count()
    )

    print(
        "Total failed chunks in MongoDB:",
        get_failed_chunk_count()
    )

    if stop_processing:
        print("\nStatus: STOPPED due to rate limit.")

    elif failed_chunks:
        print("\nStatus: COMPLETED WITH ERRORS.")

    else:
        print("\nStatus: PROCESSING FINISHED.")

    if failed_chunks:

        print("\n========== FAILED CHUNKS ==========")

        for item in failed_chunks:
            print(item)


if __name__ == "__main__":
    process_all_chunks()
