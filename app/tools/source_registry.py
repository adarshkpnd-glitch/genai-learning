
import json

from pathlib import Path
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCES_FILE = (
    PROJECT_ROOT
    / "data"
    / "sources"
    / "approved_sources.json"
)


def load_approved_sources():

    with open(SOURCES_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    return data["sources"]


def get_approved_domains():

    sources = load_approved_sources()

    domains = set()

    for source in sources:

        hostname = urlparse(
            source["base_url"]
        ).hostname

        if source["approved"] and hostname:
            domains.add(hostname.lower())

    return domains


def is_approved_url(url: str) -> bool:

    parsed = urlparse(url)

    if parsed.scheme != "https":
        return False

    if not parsed.hostname:
        return False

    if parsed.username or parsed.password:
        return False

    if parsed.port not in (None, 443):
        return False

    hostname = parsed.hostname.lower()

    approved_domains = get_approved_domains()

    return any(
        hostname == domain
        or hostname.endswith("." + domain)
        for domain in approved_domains
    )
