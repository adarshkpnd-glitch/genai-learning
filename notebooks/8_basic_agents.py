from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
import os
load_dotenv()

@tool
def add_numbers(a:int, b:int):
    """
        it will return the sum of two numbers

        Args:
            a : Number One
            b : Number Two
    """
    return a + b


@tool
def multiply_numbers(a:int, b:int):
    """
        it will return the product of two numbers

        Args:
            a : Number One
            b : Number Two
    """
    return a * b

api_key = os.getenv("GOOGLE_API_KEY")

llm = ChatGoogleGenerativeAI( 
    model="gemini-3.5-flash-lite",
    google_api_key=api_key
)
agent = create_agent(
    model=llm,
    tools=[add_numbers, multiply_numbers],
    system_prompt="You are a math teacher, and always use tool for calculation."
)

response = agent.invoke({"messages":[{"role":"user", "content":"What is 2 + 30 * 10 ?"}]})
print(response["messages"][-1].text)