from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_community.utilities import GoogleSerperAPIWrapper
import os
# import streamlit as st

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",  
    google_api_key=api_key
)

search = GoogleSerperAPIWrapper()

agent = create_agent(
    model=llm,
    tools=[search.run],
    system_prompt="You are a helpful assistant that can answer questions using Google Search. Use the search tool to find information when necessary."
)

query = "who is win ipl 2026 ?"
response = agent.invoke({"messages":[{"role":"user", "content":query}]})
print(response["messages"][-1].text)