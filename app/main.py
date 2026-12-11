
from fastapi import FastAPI

from app.schemas.research import ResearchRequest
from app.agents.baseline import run_baseline
from app.graph.research_graph import research_graph


app = FastAPI(
    title="Evidence Driven Research Agent",
    version="1.0.0"
)


@app.get("/")
def home():

    return {
        "message": "Research Agent API is running"
    }


# Existing baseline API
@app.post("/research/baseline")
def research_baseline(request: ResearchRequest):

    context = """
    Qdrant is a vector database.

    Pinecone is a managed vector database.

    Chroma is an open-source AI application database
    with vector search capabilities.
    """

    result = run_baseline(
        question=request.question,
        context=context
    )

    return {
        "question": request.question,
        "research_result": result
    }


# Complete LangGraph Research API
@app.post("/research")
def research_full(request: ResearchRequest):

    result = research_graph.invoke({
        "question": request.question
    })

    return {
        "question": request.question,
        "status": result.get("status"),
        "research_report": result.get("final_report"),
        "error": result.get("error")
    }
