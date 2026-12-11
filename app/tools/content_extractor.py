
import re

from bs4 import BeautifulSoup


MAX_TEXT_LENGTH = 30000


def extract_content(html: str):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )


    # Extract page title

    title = (
        soup.title.get_text(strip=True)
        if soup.title
        else "Untitled Page"
    )


    # Remove unwanted HTML elements

    for element in soup([
        "script",
        "style",
        "noscript",
        "svg",
        "nav",
        "footer",
        "iframe"
    ]):

        element.decompose()


    # Extract readable text

    text = soup.get_text(
        separator="\n"
    )


    # Clean unnecessary whitespace

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    clean_text = "\n".join(lines)


    clean_text = re.sub(
        r"\n{3,}",
        "\n\n",
        clean_text
    )


    # Limit extracted content

    clean_text = clean_text[:MAX_TEXT_LENGTH]


    return {
        "title": title,
        "content": clean_text
    }
