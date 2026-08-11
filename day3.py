import os
from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, Field, ValidationError

# Load environment variables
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
        config = {"temperature":1.5},
    )

    return response.text


class CustomerClass(BaseModel):
    Customer_name : str = Field(..., description = "Name of the customer")
    DOB : str = Field(..., description = "Date of birth of customer")
    Passport_No : str = Field(..., description = "Passport number of customer")
    Salary : int = Field(..., description = "Annual Income of the customer")


long_text = """
Customer Due Diligence Review – Internal Notes

On 15 June 2026, Relationship Manager Sarah Thompson met with customer Michael Andrew Johnson to complete the annual compliance review. The customer confirmed that his personal details and business activities have remained largely unchanged since the previous review.

Mr. Johnson, born on 18 September 1985, presented his United States Passport (Passport Number: XN4829156), valid until 17 September 2035, for identity verification. He currently resides at 7821 Pine Grove Drive, Bellevue, Washington 98004, USA.

The customer is the Chief Executive Officer of Northwest Digital Solutions LLC, a software consulting company focused on cloud transformation and AI solutions. The business employs approximately 120 people and reported annual revenue of around USD 18.7 million in the previous financial year.

Mr. Johnson stated that his estimated annual personal income is USD 420,000, earned through executive compensation, bonuses, and dividends. He maintains his primary banking relationship with Pacific National Bank and expects monthly business receipts between USD 180,000 and USD 250,000, with occasional international payments involving clients and vendors in Canada, Germany, Singapore, and the United Kingdom.

The purpose of the banking relationship remains business operations, including payroll, vendor payments, tax obligations, and customer invoice settlements. The customer confirmed that neither he nor his immediate family members hold any prominent public office. Screening results indicated that the customer is not a Politically Exposed Person (PEP), and no sanctions or adverse media matches were identified.

The customer reported owning 78% of Northwest Digital Solutions LLC. His Tax Identification Number (TIN) is 548-27-9136, and his tax residency is the United States. Source of wealth was declared as proceeds from software businesses and ongoing consulting revenue.

For correspondence, the customer requested that non-urgent communications be sent to michael.johnson@nwdigitalsolutions.com, while urgent matters should be directed to his mobile number +1 (206) 555-0147. His emergency contact remains Emily Johnson, reachable at +1 (425) 555-0198.

Following the review of supporting identity and financial documents, no inconsistencies were identified. The customer's overall risk assessment remains Medium Risk, and the next review is scheduled for June 2027
"""

def extract_json_with_prompt(long_text: str) -> str:
    prompt = f"""
        Return only a valid json with the following fields from the Text given below:
        - Customer Name 
        - Date Of Birth 
        - Passport Number 
        - Annual income 

        Text: 
        {long_text}

        Few shot examples: 
        Give output in the format below
        {{
            "Customer_name" : "Soumith",
            "DOB" : "13-05-1999",
            "Passport_No": "S2345t55",
            "Salary": 3456754
        }}
    """
    return call_gemini(prompt)


def extract_json_with_pydantic(long_text: str) -> str:
    prompt = f"""
        Return only a valid json with the following fields from the Text given below:
        - Customer_name
        - DOB 
        - Passport_No 
        - Salary 

        Text: 
        {long_text}
    """
    #raw_json = call_gemini(prompt)
    response = client.models.generate_content(
        model="gemini-3.1-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": CustomerClass,
        },
    )

    customer = response.parsed
    # customer = CustomerClass.model_validate_json(raw_json)
    output_json = customer.model_dump_json()
    return output_json

if __name__ == "__main__":
    print(extract_json_with_pydantic(long_text))
