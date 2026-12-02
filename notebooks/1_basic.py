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


# wfh - jan(5,23),april(27)june(11)july(6,9-rain)aug(3,31)sep(28)oct(5,6)Nov(10,12,13,18)
# leave -feb(9)mar(5,6)april(30)may(22)june(5)july(14)aug(17,25,27)sept(23)nov(2,11,23)dec(1)
# mail wfh---jan(6)mar(2,3)may(1,7,8)
# mail leave---jan(15,16)
# confused - April (28,29,30)