from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

# Model 1 (acts as first LLM)
llm_1 = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=api_key,
    temperature=0.7,
)

# Model 2 (acts as validator/improver)
llm_2 = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    google_api_key=api_key,
    temperature=0.7,
)

# Prompt for first model
first_prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in 5 lines."
)

# Prompt for second model
validation_prompt = ChatPromptTemplate.from_template(
    """
You are reviewing another AI model's response.

Question:
Explain {topic} in 5 lines.

Response:
{response}

Validate the response for correctness, improve it if needed 
Also give me first response at first.
"""
)

parser = StrOutputParser()

# First chain
chain_1 = first_prompt | llm_1 | parser

# Second chain
chain_2 = (
    {
        "response": chain_1,
        "topic": lambda x: x["topic"],
    }
    | validation_prompt
    | llm_2
    | parser
)

# Run
result = chain_2.invoke({"topic": "LangChain"})

print(result)