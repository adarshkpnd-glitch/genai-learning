from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

# Load .env from project root
# BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv()
out = StrOutputParser()

# Get Gemini API key
api_key = os.getenv("GOOGLE_API_KEY")



# Initialize free-tier Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,

   
)

prompts = ChatPromptTemplate.from_messages([
    {"role":"system", "content":"You are a translator and translate input in {language} ?"},
    {"role":"user",  "content":"{query}"},
])


# final_prompts = prompts.format_messages(language = "Hindi ?", query = "I love Python, and JavaScript ?")
# res = llm.invoke(final_prompts)
# print(res.text)


chain = prompts | llm | out

res = chain.invoke({"language":"Hinglish", "query":"I love LangChain ?"})
print(res)

# Ask a question
response = llm.invoke(
    "who is win ipl 2024 ?"
)

print(response.text)