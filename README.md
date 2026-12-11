Evidence-Driven Research Agent
An AI-powered research system that collects information from approved
documentation sources, extracts source-grounded evidence, retrieves
relevant information using hybrid search, and generates structured
research reports.
Project Overview
The project uses Python, FastAPI, LangChain, LangGraph, Groq, MongoDB,
and Sentence Transformers. Its current research domain includes vector
database documentation such as Qdrant, Pinecone, and Chroma.
Key Features
- Collect content from approved documentation sources.
- Extract readable text and split documents into chunks.
- Use an LLM to extract factual claims with supporting source text.
- Validate that supporting text exists in the original source chunk.
- Store source documents, chunks, and evidence in MongoDB.
- Generate embeddings using sentence-transformers/all-MiniLM-L6-v2
  (384 dimensions).
- Retrieve information through keyword and semantic search.
- Combine rankings using Reciprocal Rank Fusion (RRF).
- Run a multi-step research workflow using LangGraph.
- Generate structured reports with findings, limitations, and
  unanswered questions.
- Expose research functionality through FastAPI.
Research Workflow
1. Research Planner -- breaks the research question into
   subquestions.
2. Research Retrieval -- retrieves relevant evidence for each
   subquestion using hybrid search.
3. Evidence Filter -- removes low-confidence and duplicate
   evidence.
4. Evidence Relevance -- evaluates evidence relevance to the
   research question.
5. Report Generation -- creates a structured report from selected
   evidence.
```mermaid
flowchart TD
    A[Research Question] --> B[Research Planner]
    B --> C[Research Retrieval]
    C --> D[Evidence Filter]
    D --> E[Evidence Relevance]
    E --> F[Report Generation]
    F --> G[Research Report]
```
Evidence Preparation Pipeline
```mermaid
flowchart TD
    A[Approved Sources] --> B[Web Fetcher]
    B --> C[Content Extraction]
    C --> D[Document Chunking]
    D --> E[LLM Evidence Extraction]
    E --> F[Evidence Validation]
    F --> G[MongoDB Evidence Store]
    G --> H[Embedding Generation]
    H --> I[Keyword and Semantic Search]
    I --> J[Hybrid Retrieval with RRF]
```
Technology Stack
  Component         Technology
  Language          Python
API               FastAPI, Uvicorn
LLM provider      Groq
Orchestration     LangChain, LangGraph
Database          MongoDB, PyMongo
Embeddings        Sentence Transformers
Embedding model   sentence-transformers/all-MiniLM-L6-v2
Web fetching      HTTPX
HTML parsing      BeautifulSoup
Validation        Pydantic
Project Structure
evidence-research-agent/
├── app/
│   ├── agents/       # Research and evidence-processing logic
│   ├── graph/        # LangGraph research workflow
│   ├── schemas/      # Pydantic request/response models
│   ├── tools/        # Collection, processing and retrieval tools
│   ├── prompts/      # LLM prompts
│   ├── database/     # Database-related code
│   ├── config.py     # Application configuration
│   └── main.py       # FastAPI application
├── data/             # Local datasets and generated data (not committed)
├── tests/            # Tests and validation scripts
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
The structure above is a high-level guide; folder contents may vary as
the project evolves.
Getting Started
1. Clone the repository
git clone <YOUR_REPOSITORY_URL>
cd evidence-research-agent
2. Create a virtual environment
Windows (Command Prompt):
python -m venv venv
venv\Scripts\activate
macOS / Linux:
python -m venv venv
source venv/bin/activate
3. Install dependencies
python -m pip install -r requirements.txt
4. Configure environment variables
Create a .env file in the project root. Add your Groq API key:
GROQ_API_KEY=your_groq_api_key
The database connection module may require additional MongoDB settings.
Check app/config.py and the database module in your local project for
the exact variable names and defaults.

Never commit .env or expose API keys. Keep .env.example limited
to placeholders.
5. Start MongoDB
Make sure MongoDB is running and that the configured connection URI is
correct. A common local URI is:
mongodb://127.0.0.1:27017
Use the database name configured by the project.
6. Run the API
From the project root:
python -m uvicorn app.main:app --reload
- API root: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
API Endpoints
  Method   Endpoint               Purpose
  GET      /                    API root / health check
POST     /research/baseline   Run the baseline research flow
POST     /research            Run the LangGraph research workflow

Use Swagger UI to inspect the request schemas and try the endpoints.
Exact request fields are defined in the project's Pydantic schemas.
How Hybrid Search Works
- Keyword search helps find exact technical terms and phrases.
- Semantic search uses embeddings to find text with similar
  meaning even when the wording differs.
- Reciprocal Rank Fusion (RRF) combines the ranked results from
  both methods.
This approach uses both exact-term matching and semantic similarity.
Evidence Grounding
The extraction prompt asks the LLM to return claims with supporting text
from the source chunk. A validation step checks whether the supporting
text exists in that original chunk. This improves traceability and
reduces unsupported claims, but it does not guarantee independent
verification or correctness. Evidence should still be reviewed.
Running Tests
Run available test scripts from the project root. For example:
python test_research_graph.py
Some checks are standalone scripts rather than a fully configured
automated test suite. Review each test file for its setup and
dependencies.
Security and Git Hygiene
Do not commit: - .env files or API keys - venv/ or .venv/ - Python
cache files - Local database files, backups, or generated data excluded
by .gitignore
Current Status
The FastAPI application and LangGraph research pipeline have been tested
to generate structured research reports. The current workflow includes
planning, retrieval, evidence filtering, relevance evaluation, and
report generation.

The project is evolving. Evidence verification, evaluation coverage,
deployment configuration, and UI integration can be improved further.
Future Improvements
- Improve claim-level evidence verification and evaluation.
- Build a UI for submitting research questions and viewing reports.
- Add execution tracing and workflow observability.
- Expand automated tests for the API and research pipeline.
- Deploy with production-grade secrets, logging, and monitoring.
Author
Adarsh Pandey