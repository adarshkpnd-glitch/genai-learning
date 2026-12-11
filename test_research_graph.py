from app.graph.research_graph import research_graph


initial_state = {
    "question": "Explain Qdrant vector database architecture and its main features."
}

print("\nStarting Complete Research Graph...\n")

result = research_graph.invoke(initial_state)

print("\n========== FINAL RESEARCH REPORT ==========\n")

print(result.get("final_report"))

print("\n========== WORKFLOW STATUS ==========")
print(result.get("status"))

print("\n========== ERROR ==========")
print(result.get("error"))