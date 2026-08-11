import requests
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

# Read API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

def call_gemini(prompt: str) -> str:
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
        config = {
            "temperature":0.2,
            "tools": [get_live_weather,get_coordinates]
        },
    )

    return response.text




def get_live_weather(latitude: float, longitude: float) -> dict:
    """
    Fetch live weather data from Open-Meteo.

    Args:
        latitude (float): Latitude of the location.
        longitude (float): Longitude of the location.

    Returns:
        dict: Current weather information.
    """
    try:
        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={latitude}"
            f"&longitude={longitude}"
            "&current=temperature_2m,relative_humidity_2m,apparent_temperature,"
            "is_day,precipitation,rain,showers,snowfall,weather_code,"
            "cloud_cover,surface_pressure,wind_speed_10m,wind_direction_10m,"
            "wind_gusts_10m"
            "&timezone=auto"
        )

        response = requests.get(url, timeout=10)
        response.raise_for_status()

        data = response.json()

        current = data.get("current", {})
        print(current)
        return {
            "latitude": data.get("latitude"),
            "longitude": data.get("longitude"),
            "timezone": data.get("timezone"),
            "weather": current,
        }
    except Exception as exc:
        print(f"Error: {exc}")

def get_coordinates(city: str) -> dict:
    """
    Get latitude and longitude for a city using the Open-Meteo Geocoding API.

    Args:
        city (str): Name of the city (e.g., "Hyderabad").

    Returns:
        dict: Location details including latitude and longitude.

    Raises:
        ValueError: If the city is not found.
    """

    url = "https://geocoding-api.open-meteo.com/v1/search"

    params = {
        "name": city,
        "count": 1,          # Return only the best match
        "language": "en",
        "format": "json"
    }

    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()

    data = response.json()

    if "results" not in data or not data["results"]:
        raise ValueError(f"No location found for '{city}'.")

    location = data["results"][0]
    print(location)
    return {
        "city": location["name"],
        "country": location.get("country"),
        "state": location.get("admin1"),
        "latitude": location["latitude"],
        "longitude": location["longitude"],
        "timezone": location.get("timezone"),
    }

# Example
if __name__ == "__main__":
    prompt = """
        Whats the current weather in Nalgonda.
    """
    print(call_gemini(prompt))