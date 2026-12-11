
import httpx

from app.tools.source_registry import is_approved_url


MAX_RESPONSE_SIZE = 2 * 1024 * 1024  # 2 MB


def fetch_html(url: str) -> str:

    # Step 1: Check approved domain

    if not is_approved_url(url):
        raise ValueError("URL is not approved")


    # Step 2: Configure HTTP client

    headers = {
        "User-Agent": "EvidenceResearchAgent/1.0",
        "Accept": "text/html"
    }

    timeout = httpx.Timeout(15.0)


    # Step 3: Fetch webpage

    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers=headers
    ) as client:

        with client.stream("GET", url) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "content-type", ""
            ).lower()

            if not (
                "text/html" in content_type
                or "application/xhtml+xml" in content_type
            ):
                raise ValueError(
                    "URL did not return an HTML document"
                )

            content = bytearray()

            for chunk in response.iter_bytes():

                content.extend(chunk)

                if len(content) > MAX_RESPONSE_SIZE:
                    raise ValueError(
                        "Webpage exceeded 2 MB limit"
                    )

            encoding = response.encoding or "utf-8"

            return content.decode(
                encoding,
                errors="replace"
            )
