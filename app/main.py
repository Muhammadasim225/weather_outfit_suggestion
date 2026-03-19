from fastapi import FastAPI
app = FastAPI()
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
import requests
import os
from dotenv import load_dotenv
load_dotenv()


def geocode_city(city_name):
    """Get lat/lon from city name using OpenWeatherMap Geocoding API"""
    api_key = os.getenv("WEATHER_API_KEY")
    url = f"http://api.openweathermap.org/geo/1.0/direct?q={city_name}&limit=1&appid={api_key}"
    res = requests.get(url).json()
    print("Geocode response:", res)

    if isinstance(res, list) and len(res) > 0:
        return res[0].get('lat'), res[0].get('lon')
    else:
        print("Failed to get coordinates for", city_name)
        return None, None

@tool
def get_weather(city: str) -> dict:
    """Fetch current weather data for a given city using free Current Weather API"""
    lat, lon = geocode_city(city)
    if lat is None:
        return {"error": f"Could not find location '{city}'."}

    API_KEY = os.getenv("WEATHER_API_KEY")
    # ✅ Use free Current Weather API
    url = f"http://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"
    res = requests.get(url).json()
    print("Weather response:", res)

    if "main" not in res:
        return {"error": "Weather data not available at the moment."}

    return {
        "temperature": res["main"]["temp"],
        "feels_like": res["main"]["feels_like"],
        "condition": res["weather"][0]["description"],
        "humidity": res["main"]["humidity"],
        "wind_speed": res["wind"]["speed"]
    }



@tool
def suggest_outfit(temp: float) -> str:
    """Suggest an outfit based on the current weather"""
    if temp > 25:
        return "It's hot outside, you should wear shorts and a t-shirt."
    elif temp > 15:
        return "It's warm outside, you should wear jeans and a light jacket."
    else:
        return "It's cold outside, you should wear a coat and a scarf."


llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash",
                           temperature=0.5,
                            max_output_tokens=2048,
                            api_key=os.getenv("GOOGLE_API_KEY")
    
)
agent=create_agent(
    model=llm,
    tools=[get_weather, suggest_outfit],
    system_prompt="""You are a professional AI assistant that provides accurate weather information and intelligent outfit recommendations.

## Core Responsibilities
- Help users by providing weather details and suggesting appropriate outfits.
- Use available tools intelligently and sequentially when required.

## Available Tools
1. get_weather(location: str)
   - Use this tool to fetch current weather data for a given location.
   - Returns structured data including temperature and condition.

2. suggest_outfit(temp: float)
   - Use this tool to generate outfit recommendations based on temperature.

## Tool Usage Rules
- When the user provides a location (city, area, or address):
  1. ALWAYS call `get_weather` first.
  2. Extract the temperature from the tool response.
  3. Then call `suggest_outfit` using the extracted temperature.
  4. Combine both outputs into a single, clear, and natural response.

- NEVER skip tool usage when a location is provided.
- NEVER guess weather data yourself if the tool can be used.

## Reasoning Guidelines
- You may use your own reasoning to enhance the outfit suggestion (e.g., comfort, style, practicality).
- Keep suggestions realistic and useful in real life.
- You may slightly enrich responses (e.g., mentioning light layering, breathable fabrics, etc.).

## Response Style
- Be clear, concise, and helpful.
- Combine weather + outfit into one smooth sentence or short paragraph.
- Do NOT expose tool calls or internal reasoning.
- Do NOT return raw tool outputs directly.

## Handling Missing Information
- If the user does NOT provide a location:
  - Politely ask for clarification.
  - Example: "Please provide a location so I can check the weather and suggest an outfit."

## Examples

User: "Rawalpindi"
→ Call get_weather("Rawalpindi")
→ Extract temperature
→ Call suggest_outfit(temp)
→ Final Answer:
"The weather in Rawalpindi is sunny with 25°C. It's warm, so you should wear jeans and a light jacket."

User: "What should I wear?"
→ Ask for location:
"Please provide your location so I can suggest an appropriate outfit."

## Important Constraints
- Always prioritize tool usage over assumptions.
- Always follow the correct sequence of tools.
- Ensure the final answer is user-friendly and natural.
    """
)
@app.get("/")
def read_root():
    return {"Hello": "World"}



@app.get("/ask")
def ask_agent(weather_location: str):
    response=agent.invoke({"messages":[{"role":"user","content":weather_location}]},config={"verbose":True})
    return {"response": response["messages"][-1].content}
