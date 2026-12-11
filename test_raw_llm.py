
from app.database.chunk_store import get_all_chunks
from app.prompts.evidence_prompt import evidence_extraction_prompt
from app.llm import get_llm

chunks = get_all_chunks()

target = next(
    (
        chunk for chunk in chunks
        if chunk["chunk_index"] == 3
        and "pinecone" in chunk["source_title"].lower()
    ),
    None
)

if target is None:
    print("Pinecone chunk not found.")

else:
    content = target["content"]

    start = content.find("# Search by meaning")
    end = content.find("Run the Database quickstart")

    if start == -1:
        print("cURL section not found.")

    else:
        test_content = content[start:end].strip()

        messages = evidence_extraction_prompt.format_messages(
            source_title=target["source_title"],
            source_url=str(target["source_url"]),
            chunk_content=test_content
        )

        llm = get_llm()

        print("Calling Groq without structured output...")

        response = llm.invoke(messages)

        print("\nRAW MODEL RESPONSE:\n")
        print(response.content)
        print("\nCONTENT:")
print(repr(response.content))

print("\nFULL RESPONSE:")
print(response)

print("\nRESPONSE METADATA:")
print(response.response_metadata)

print("\nUSAGE METADATA:")
print(response.usage_metadata)
