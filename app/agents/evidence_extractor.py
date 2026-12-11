
import re
import time
from uuid import uuid4

from app.llm import get_llm
from app.prompts.evidence_prompt import evidence_extraction_prompt
from app.schemas.evidence import (
    Evidence,
    EvidenceExtractionResult
)


# Initialize LLM
llm = get_llm()

# Enable strict structured JSON output
structured_llm = llm.with_structured_output(
    EvidenceExtractionResult,
    method="json_schema",
    strict=True
)

evidence_chain = evidence_extraction_prompt | structured_llm


# Retry configuration
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 10


def call_evidence_chain(inputs: dict):
    """
    Separate wrapper for easier unit testing.
    """
    return evidence_chain.invoke(inputs)


def is_temporary_rate_limit(error: Exception) -> bool:
    """
    Identify temporary Groq rate-limit errors.
    """

    error_text = str(error).lower()

    # Daily quota errors are not temporary
    daily_limit_keywords = [
        "tokens per day",
        "requests per day",
        "daily limit",
        "quota exceeded"
    ]

    if any(keyword in error_text for keyword in daily_limit_keywords):
        return False

    temporary_keywords = [
        "tokens per minute",
        "requests per minute",
        "rate limit reached",
        "rate_limit_exceeded"
    ]

    return any(
        keyword in error_text
        for keyword in temporary_keywords
    )


def invoke_with_retry(inputs: dict):
    """
    Retry temporary Groq rate-limit errors
    using exponential backoff.
    """

    for attempt in range(MAX_RETRIES + 1):

        try:
            return call_evidence_chain(inputs)

        except Exception as error:

            if not is_temporary_rate_limit(error):
                raise

            if attempt == MAX_RETRIES:
                print("Maximum retry attempts reached.")
                raise

            wait_time = INITIAL_RETRY_DELAY * (2 ** attempt)

            print(
                f"Temporary rate limit detected. "
                f"Retry {attempt + 1}/{MAX_RETRIES} "
                f"after {wait_time} seconds..."
            )

            time.sleep(wait_time)



def normalize_text(text: str) -> str:
    """
    Normalize whitespace and spacing around structural
    punctuation for source evidence comparison.
    """

    if not text:
        return ""

    # Normalize special whitespace characters
    text = text.replace("\u00a0", " ")
    text = text.replace("\u200b", "")

    # Remove shell line-continuation backslashes
    text = re.sub(r"\\(?=\s)", " ", text)

    # Normalize multiple spaces and line breaks
    text = re.sub(r"\s+", " ", text)

    # Normalize spaces around structural punctuation
    # Example: "topK: 1 ," -> "topK:1,"
    text = re.sub(
        r"\s*([,:{}\[\]();])\s*",
        r"\1",
        text
    )

    return text.strip()



def validate_evidence_quality(
    claim: str,
    supporting_text: str
) -> tuple[bool, str]:
    """
    Apply conservative deterministic quality checks.
    This does not replace exact source validation.
    """

    if not claim or not supporting_text:
        return False, "Claim or supporting text is empty."

    support = supporting_text.strip()
    support_lower = support.lower()

    # 1. Reject navigation, promotional and instructional text.
    instruction_patterns = [
        r"^learn\b",
        r"^get started\b",
        r"^start free\b",
        r"^clone\b",
        r"^click\b",
        r"^sign up\b",
        r"^log in\b",
        r"^explore\b",
        r"^discover\b",
        r"^read more\b",
        r"^create collections\b",
    ]

    for pattern in instruction_patterns:
        if re.search(pattern, support_lower):
            return False, "Instructional or navigation-style text."

    # 2. Reject context-dependent sentence openings.
    context_patterns = [
        r"^it\b",
        r"^this\b",
        r"^these\b",
        r"^those\b",
        r"^they\b",
        r"^you\b",
        r"^built for\b",
        r"^designed for\b",
    ]

    for pattern in context_patterns:
        if re.search(pattern, support_lower):
            return False, "Supporting text lacks clear subject context."

    return True, "Quality checks passed."


def debug_supporting_text(
    supporting_text: str,
    chunk_content: str
):
    """
    Print exact mismatch details for debugging.
    """

    normalized_support = normalize_text(supporting_text)
    normalized_chunk = normalize_text(chunk_content)

    print("\n--- SUPPORTING TEXT DEBUG ---")

    print("\nMODEL SUPPORTING TEXT:")
    print(repr(supporting_text))

    print("\nNORMALIZED MODEL TEXT:")
    print(repr(normalized_support))

    print("\nNORMALIZED SOURCE CHUNK:")
    print(repr(normalized_chunk))

    print("\nMATCH RESULT:")
    print(normalized_support in normalized_chunk)

    print("--- END DEBUG ---\n")


def validate_supporting_text(
    supporting_text: str,
    chunk_content: str
) -> bool:
    """
    Ensure supporting text exists in the original source chunk.
    Comparison is whitespace and line-continuation tolerant.
    """

    if not supporting_text or not supporting_text.strip():
        return False

    normalized_support = normalize_text(supporting_text)
    normalized_chunk = normalize_text(chunk_content)

    return normalized_support in normalized_chunk


class EvidenceValidationError(Exception):
    """Raised when evidence validation fails."""

    def __init__(self, message, valid_evidence=None):
        super().__init__(message)
        self.valid_evidence = valid_evidence or []


def extract_evidence(
    source_title: str,
    source_url: str,
    chunk_content: str
) -> list[Evidence]:

    if not chunk_content or not chunk_content.strip():
        return []

    try:

        result = invoke_with_retry({
            "source_title": source_title,
            "source_url": str(source_url),
            "chunk_content": chunk_content
        })

        if result is None:
            return []

        extracted_evidence = []
        invalid_count = 0

        for item in result.evidence:

            claim = item.claim.strip()
            supporting_text = item.supporting_text.strip()

            if not claim or not supporting_text:
                invalid_count += 1
                continue

            if not validate_supporting_text(
                supporting_text,
                chunk_content
            ):

                invalid_count += 1

                print(
                    "Skipped evidence: supporting text "
                    "not found in source chunk."
                )

                debug_supporting_text(
                    supporting_text,
                    chunk_content
                )

                continue


            # Validate evidence quality after source validation
            is_valid, reason = validate_evidence_quality(
                claim,
                supporting_text
            )

            if not is_valid:
                invalid_count += 1

                print(
                    f"Skipped evidence: quality validation failed. "
                    f"Reason: {reason}"
                )

                print(f"Claim: {claim}")
                print(f"Supporting text: {supporting_text}")

                continue


            evidence = Evidence(
                evidence_id=str(uuid4()),
                source_title=source_title,
                source_url=source_url,
                claim=claim,
                supporting_text=supporting_text,
                evidence_type="context",
                confidence=item.confidence
            )

            extracted_evidence.append(evidence)

        # Do not mark a chunk successful if any generated
        # evidence failed validation.
        if invalid_count > 0:

            raise EvidenceValidationError(
    f"{invalid_count} evidence items failed "
    f"source validation. "
    f"{len(extracted_evidence)} valid items found.",
    valid_evidence=extracted_evidence
)

        print(
            f"Evidence extracted successfully: "
            f"{len(extracted_evidence)}"
        )

        return extracted_evidence

    except Exception as error:

        print(f"Evidence extraction failed: {error}")
        raise
