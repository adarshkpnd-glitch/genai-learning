
from langchain_core.messages import HumanMessage, ToolMessage

from app.llm import get_llm
from app.tools.agent_tools import search_research_evidence


# 1. Register research tool with LLM
tools = [search_research_evidence]
tools_by_name = {
    tool.name: tool
    for tool in tools
}

llm = get_llm().bind_tools(tools)


# 2. Initial research question

messages = [
    HumanMessage(
        content="""
        Research Qdrant vector database architecture.

        Strict instructions:
        1. Use only the evidence returned by the research tool.
        2. Do not add facts from your own knowledge.
        3. Every factual claim must be supported by retrieved evidence.
        4. Include the source title and source URL.
        5. If evidence is insufficient, clearly say:
           "Insufficient evidence found."
        6. Never invent features, statistics, or references.
        """
    )
]



# 3. Agent tool execution loop
max_iterations = 5

for iteration in range(max_iterations):

    print(f"\nAgent iteration: {iteration + 1}")

    response = llm.invoke(messages)
    messages.append(response)

    # Check whether LLM requested a tool
    if not response.tool_calls:
        print("\nFinal Answer:")
        print(response.content)
        break

    # Execute requested tools
    for tool_call in response.tool_calls:

        selected_tool = tools_by_name[tool_call["name"]]

        print(f"Executing tool: {tool_call['name']}")

        tool_result = selected_tool.invoke(
            tool_call["args"]
        )

        messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call["id"]
            )
        )

else:
    print("\nMaximum iterations reached.")
