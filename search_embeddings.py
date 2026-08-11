import json
import numpy as np
from sentence_transformers import SentenceTransformer
import os
from dotenv import load_dotenv
from google import genai

# Load the same embedding model used during indexing
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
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

# Load stored embeddings
with open("pdf_embeddings.json", "r", encoding="utf-8") as f:
    embedding_data = json.load(f)


def cosine_similarity(a, b):
    """Compute cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def search(query, top_k=5):
    # Generate embedding for the query
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # Calculate similarity with each stored chunk
    results = []

    for item in embedding_data:
        score = cosine_similarity(query_embedding, item["embedding"])
        results.append({
            "score": float(score),
            "chunk_id": item["chunk_id"],
            "text": item["text"],
            "metadata": item["metadata"]
        })

    # Sort by similarity
    results.sort(key=lambda x: x["score"], reverse=True)

    return results[:top_k]

def Answer_query(query, results):
    context = ""
    for r in results:
        context = context + r
    prompt = f"""
        Answer the following user query based on the given context below. Do not deviate out of thhe context and answer it on your own.

        User query: {query}
        context: {context}
    """
    answer = call_gemini(prompt)
    return answer

if __name__ == "__main__":
    query = input("Enter your query: ")

    top_results = search(query)

    print("\nTop 5 Results\n" + "=" * 50)
    context = []
    for i, result in enumerate(top_results, start=1):
        print(f"\nResult {i}")
        print(f"Score : {result['score']:.4f}")
        print(f"Page  : {result['metadata'].get('page')}")
        print(f"Chunk : {result['chunk_id']}")
        print("-" * 50)
        print(result["text"])
        context.append(result["text"])
    print("\nFinal Answer\n" + "=" * 50)
    print(Answer_query(query,context))