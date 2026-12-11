
from langchain_groq import ChatGroq

from app.config import settings


llm = ChatGroq(
    model=settings.GROQ_MODEL,
    temperature=0,
    max_tokens=4096,
    reasoning_effort="low",
    api_key=settings.GROQ_API_KEY
)


def get_llm():
    return llm
