from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import json
import os

# Load environment variables
load_dotenv()

# Load embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Path to your PDF
pdf_path = "22365_3_Prompt Engineering_v7 (1).pdf"

# Load PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"Pages loaded: {len(documents)}")

# Split the document into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Total chunks: {len(chunks)}")

# Generate embeddings
embedding_data = []

for i, chunk in enumerate(chunks):
    embedding = model.encode(
        chunk.page_content,
        normalize_embeddings=True
    ).tolist()

    embedding_data.append({
        "chunk_id": i,
        "text": chunk.page_content,
        "metadata": chunk.metadata,
        "embedding": embedding
    })

# Save embeddings to JSON
output_file = "pdf_embeddings.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(embedding_data, f, ensure_ascii=False, indent=2)

print(f"Saved {len(embedding_data)} embeddings to '{output_file}'")