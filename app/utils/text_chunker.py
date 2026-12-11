
from langchain_text_splitters import RecursiveCharacterTextSplitter


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ". ", " ", ""]
)


def split_text_into_chunks(text: str) -> list[str]:

    if not text or not text.strip():
        return []

    chunks = text_splitter.split_text(text)

    return chunks
