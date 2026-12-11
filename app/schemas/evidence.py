
from pydantic import BaseModel, Field, ConfigDict, HttpUrl
from typing import Literal


class ExtractedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(
        ...,
        description="A factual claim supported by the source text."
    )

    supporting_text: str = Field(
        ...,
        description="Exact text copied from the original documentation chunk."
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Extraction quality confidence between 0 and 1."
    )


class EvidenceExtractionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence: list[ExtractedClaim] = Field(
        ...,
        description="List of extracted factual evidence. Empty list if none."
    )


class Evidence(BaseModel):
    evidence_id: str
    source_title: str
    source_url: HttpUrl
    claim: str
    supporting_text: str
    evidence_type: Literal[
        "supporting",
        "contradicting",
        "context"
    ] = "context"
    published_date: str | None = None
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0
    )
