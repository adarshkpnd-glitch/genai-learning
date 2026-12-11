
from pydantic import BaseModel, HttpUrl, Field


class SourceDocument(BaseModel):

    source_title: str

    source_url: HttpUrl

    content: str = Field(min_length=1)

    content_hash: str

    fetched_at: str
