# Evidence-Driven Research Agent

An AI-powered research system that autonomously plans research, retrieves supporting evidence, evaluates its relevance, and generates structured research reports.

## 1. Project Overview

The Evidence-Driven Research Agent is designed to answer research questions using collected and stored documentary evidence.

Instead of directly generating answers from an LLM's general knowledge, the system follows an evidence-driven workflow. It breaks a research question into smaller subquestions, retrieves relevant evidence using hybrid search, filters and evaluates the evidence, and generates a structured research report.

## 2. Key Features

- **Automated Research Planning:** Converts the main research question into multiple subquestions.
- **Hybrid Retrieval:** Combines keyword-based and semantic search to retrieve relevant evidence.
- **Evidence Filtering:** Removes low-confidence and duplicate evidence.
- **Evidence Relevance Evaluation:** Uses an LLM to evaluate evidence relevance.
- **Structured Report Generation:** Generates an executive summary, findings, limitations, and unanswered questions.
- **FastAPI Integration:** Exposes research functionality through REST API endpoints.
- **MongoDB Storage:** Stores research documents, processed chunks, and extracted evidence.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| FastAPI | REST API development |
| LangChain | LLM integration and prompt management |
| LangGraph | Research workflow orchestration |
| Groq | LLM inference |
| MongoDB | Data and evidence storage |
| Sentence Transformers | Text embeddings |
| BeautifulSoup | Web content extraction |
| Pydantic | Data validation |

## 4. System Architecture

The system follows a multi-stage research pipeline:

1. User submits a research question.
2. Research Planner generates subquestions.
3. Research Retrieval retrieves evidence for each subquestion.
4. Evidence Filter removes low-confidence and duplicate records.
5. Evidence Relevance evaluates retrieved evidence.
6. Report Generation creates the final structured report.
7. FastAPI returns the report to the user.

## 5. Research