from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph,START,END
from pydantic import BaseModel,Field
from typing import Literal

## Libs for Agents
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langchain.tools import tool

class FlowState(BaseModel):
    question:str = Field(description="User Asked Question")
    category: Literal['coding','google_search','weather'] = Field(default="google_search")
    answer : str = Field(default="")

class QuestionCategory(BaseModel):
    category: Literal['coding','google_search','weather'] = Field(description="question category")

llm = ChatGroq(model="openai/gpt-oss-20b")

search = GoogleSerperAPIWrapper(serper_api_key="ef3869d8402b92a40eef955307a7483a82be6160")
tools=[search.run]

google_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a agent and can search for any question on google."
)


## Weather Agent

import requests

@tool
def get_weather(city: str):
    """Get current weather details for any city."""

    try:
        # Step 1: Find city latitude and longitude
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"

        geo_response = requests.get(
            geo_url,
            params={
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json"
            },
            timeout=10
        )

        geo_response.raise_for_status()
        geo_data = geo_response.json()

        if not geo_data.get("results"):
            return f"City {city} not found."

        location = geo_data["results"][0]

        latitude = location["latitude"]
        longitude = location["longitude"]
        city_name = location["name"]
        country = location.get("country", "")

        # Step 2: Get current weather
        weather_url = "https://api.open-meteo.com/v1/forecast"

        weather_response = requests.get(
            weather_url,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": (
                    "temperature_2m,"
                    "relative_humidity_2m,"
                    "apparent_temperature,"
                    "weather_code,"
                    "wind_speed_10m"
                ),
                "timezone": "auto"
            },
            timeout=10
        )

        weather_response.raise_for_status()
        weather_data = weather_response.json()

        current = weather_data["current"]

        # Step 3: Convert weather code into condition
        weather_codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Fog",
            48: "Depositing rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Slight snow",
            73: "Moderate snow",
            75: "Heavy snow",
            80: "Rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",
            95: "Thunderstorm"
        }

        condition = weather_codes.get(
            current["weather_code"],
            "Unknown weather condition"
        )

        # Step 4: Return weather details
        return f"""
        Current Weather in {city_name}, {country}

        Temperature: {current['temperature_2m']}°C
        Feels Like: {current['apparent_temperature']}°C
        Condition: {condition}
        Humidity: {current['relative_humidity_2m']}%
        Wind Speed: {current['wind_speed_10m']} km/h
        Last Updated: {current['time']}
        """

    except requests.exceptions.RequestException as e:
        return f"Weather API error: {str(e)}"

    except Exception as e:
        return f"Something went wrong: {str(e)}"


weather_agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="""
    You are a weather assistant.
    Use get_weather tool to fetch actual weather information.
    Never guess or invent weather details.
    Always mention city name and temperature.
    """
)

def check_question_category(state:FlowState) -> FlowState:

    st_llm =llm.with_structured_output(QuestionCategory)
    res= st_llm.invoke(f"i want to know category if my question ,question is : {state.question}")
    state.category= res.category
    return state


def check_question_category(state: FlowState) -> FlowState:

    st_llm = llm.with_structured_output(
        QuestionCategory,
        method="json_schema",
        strict=True
    )

    res = st_llm.invoke(
        f"""
        Identify the category of this question:

        Question: {state.question}

        Choose one category:
        coding, google_search, weather
        """
    )

    state.category = res.category

    print("Detected Category:", state.category)

    return state


flow = FlowState(question="i want to write code in the python")
print(check_question_category(flow))


def route(state:FlowState) -> Literal['coding', 'google_search', 'weather']:
    return state.category

def coding_node(state:FlowState) -> FlowState:
    print("Coding NODE...")
    res = llm.invoke(f"You are a coding expert: {state.question}")
    state.answer = res.content
    return state

def weather_node(state:FlowState) -> FlowState:
    res = weather_agent.invoke({"messages":[
        {"role":"user", "content":state.question}
    ]})
    state.answer = res["messages"][-1].content
    return state


def google_search_node(state:FlowState) -> FlowState:
    res = google_agent.invoke({"messages":[
        {"role":"user", "content":state.question}
    ]})
    state.answer = res["messages"][-1].content
    return state

graph = StateGraph(FlowState)

graph.add_node("check_question_category", check_question_category)
graph.add_node("coding", coding_node)
graph.add_node("weather", weather_node)
graph.add_node("google_search", google_search_node)

graph.add_edge(START, "check_question_category")
graph.add_conditional_edges("check_question_category", route)
graph.add_edge("coding", END)
graph.add_edge("weather", END)
graph.add_edge("google_search", END)

graph = graph.compile()

from IPython.display import Image
Image(graph.get_graph().draw_mermaid_png())

response = graph.invoke({"question":"What is the current  temprature of noida?"})
# print(response)
print(response["answer"])








