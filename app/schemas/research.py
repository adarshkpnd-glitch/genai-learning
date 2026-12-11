
from pydantic import BaseModel, Field, HttpUrl
from typing import List, Literal


class ResearchRequest(BaseModel):
    question: str = Field(
        min_length=10,
        description="Research question provided by user"
    )


class ResearchPlan(BaseModel):
    main_question: str
    subquestions: List[str] = Field(max_length=4)
    research_goal: str


class ResearchReport(BaseModel):
    title: str
    executive_summary: str
    findings: List[str]
    limitations: List[str]
    unanswered_questions: List[str] = Field(default_factory=list)


class ResearchBrief(BaseModel):
    id: str

    question: str

    expected_topics: List[str]

    split: Literal["dev", "test"]

    reference_urls: List[HttpUrl] = Field(
        default_factory=list
    )

class EvidenceRelevance(BaseModel):
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    is_relevant: bool
    reason: str
