from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
import os
from typing import List

load_dotenv()

# Get Gemini API key
api_key = os.getenv("GOOGLE_API_KEY")

# Initialize free-tier Gemini model
llm = ChatGoogleGenerativeAI( 
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)

text = "Hello, My name is Prateek Mishra, " \
"Email is prateek29mishra@gmail.com and my age is 29"

class InputModel(BaseModel):
    name:str = Field(description="Complete Name")
    email:str = Field(description="Email Address") 
    age:int = Field(description="Age")

structured_llm = llm.with_structured_output(InputModel)

res = structured_llm.invoke(f"Please give me only name, email and age from this text: {text}")

print(res.model_dump_json())


class Movies(BaseModel):
    title:str = Field(description="Movie Title")
    year:int = Field(description="Movie Released Year.")


class AllMoviews(BaseModel):
    movies:List[Movies]

movie_llm = llm.with_structured_output(AllMoviews)

res = movie_llm.invoke("Give me three Sci-Fi movie")

print(res)