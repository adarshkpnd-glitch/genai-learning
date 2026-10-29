from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import os

# Load .env from project root
# BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv()

# Get Gemini API key
api_key = os.getenv("GOOGLE_API_KEY")



# Initialize free-tier Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,

   
)

## static prompt

prompts = [
    ("system", "You are a java developer."),    ### "system", "ai", , 'user'
    ("user", "How to sort the array.")
]

res = llm.invoke(prompts)
print(res.text)

# Ask a question
response = llm.invoke(
    "who is win ipl 2024 ?"
)

print(response.text)