import os
from dotenv import load_dotenv
from typing import List
from google import genai

# Load environment variables
load_dotenv()

# Configure Gemini API Client 
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def get_embedding(text: str) -> List[float]:
    """
    Generate embedding using Gemini's current stable model.
    """
    result = client.models.embed_content(
        model="gemini-embedding-001",  # ✅ Fixed: Using the active model
        contents=text
    )
    return result.embeddings[0].values


def get_query_embedding(text: str) -> List[float]:
    """
    Same embedding for query.
    """
    result = client.models.embed_content(
        model="gemini-embedding-001",  # ✅ Fixed: Using the active model
        contents=text
    )
    return result.embeddings[0].values