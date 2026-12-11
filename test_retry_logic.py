
from unittest.mock import patch

from app.agents.evidence_extractor import invoke_with_retry


# TEST 1: Successful request
print("\nTEST 1: Successful request")

with patch(
    "app.agents.evidence_extractor.call_evidence_chain",
    return_value="SUCCESS"
) as mock_invoke:

    result = invoke_with_retry({"test": "data"})

    assert result == "SUCCESS"
    assert mock_invoke.call_count == 1

    print("PASSED: Successful request works.")


# TEST 2: Temporary rate limit, then success
print("\nTEST 2: Temporary rate limit retry")

with patch(
    "app.agents.evidence_extractor.call_evidence_chain",
    side_effect=[
        Exception("429 tokens per minute rate_limit_exceeded"),
        "SUCCESS"
    ]
) as mock_invoke:

    with patch("app.agents.evidence_extractor.time.sleep") as mock_sleep:

        result = invoke_with_retry({"test": "data"})

        assert result == "SUCCESS"
        assert mock_invoke.call_count == 2
        assert mock_sleep.call_count == 1

        print("PASSED: Retry worked after temporary rate limit.")


# TEST 3: Daily quota error should not retry
print("\nTEST 3: Daily quota error")

with patch(
    "app.agents.evidence_extractor.call_evidence_chain",
    side_effect=Exception("tokens per day quota exceeded")
) as mock_invoke:

    try:
        invoke_with_retry({"test": "data"})
    except Exception:
        pass

    assert mock_invoke.call_count == 1

    print("PASSED: Daily quota error was not retried.")


print("\nAll retry tests completed successfully!")
