
from app.llm import get_llm
from app.schemas.research import ResearchPlan
from app.prompts.research_planner_prompt import research_planner_prompt


# Get configured Groq LLM
llm = get_llm()

# Force LLM to return ResearchPlan structured output
structured_llm = llm.with_structured_output(
    ResearchPlan,
    method="json_schema",
    strict=True
)

# Connect prompt with structured LLM
research_planner_chain = research_planner_prompt | structured_llm


def create_research_plan(question: str) -> ResearchPlan:
    """
    Generate a structured research plan from the user's question.
    """

    if not question or len(question.strip()) < 10:
        raise ValueError("Research question must contain at least 10 characters.")

    result = research_planner_chain.invoke(
        {"question": question.strip()}
    )

    return result
