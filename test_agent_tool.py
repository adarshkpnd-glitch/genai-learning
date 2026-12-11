
from app.tools.agent_tools import search_research_evidence

result = search_research_evidence.invoke({
    "query": "Qdrant vector database architecture",
    "limit": 5
})

print("\nTool Execution Successful")
print("Evidence Results:")

print(result)
