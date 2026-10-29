from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
load_dotenv()

# Get Groq API key
api_key = os.getenv("GROQ_API_KEY")


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=api_key,
    streaming=True
)

question = "explain generative AI in simple words ?"

res=llm.stream(question)
for chunk in res:
    print(chunk.text, end="", flush=True)
