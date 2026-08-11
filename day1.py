import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# Read API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Prompt
prompt = "Whats the weather like in Hyderabad"

# Generate response
response = client.models.generate_content(
    model="gemini-3.1-flash-lite",
    contents=prompt,
    config = {"temperature":0.2},
)

print(response.usage_metadata.total_token_count)
print(response.text)