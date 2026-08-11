from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import json
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings


# Load API Key
load_dotenv()



# Path to your PDF
pdf_path = "22365_3_Prompt Engineering_v7 (1).pdf"

# Load PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

print(f"Pages loaded: {len(documents)}")

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Split documents into chunks
chunks = text_splitter.split_documents(documents)

print(f"Total chunks: {len(chunks)}")

# Print first chunk
print("\nFirst Chunk:\n")
print(chunks[19].page_content)

# Print metadata
print("\nMetadata:")
print(chunks[0].metadata)


# embeddings = GoogleGenerativeAIEmbeddings(
#     model="models/gemini-embedding-001",
#     google_api_key=os.getenv("GEMINI_API_KEY")
# )

# # Generate embeddings for all chunks
# embedding_data = []

# for i, chunk in enumerate(chunks):
#     vector = embeddings.embed_query(chunk.page_content)

#     embedding_data.append({
#         "id": i,
#         "text": chunk.page_content,
#         "metadata": chunk.metadata,
#         "embedding": vector
#     })

# # Save embeddings to JSON
# with open("pdf_embeddings.json", "w", encoding="utf-8") as f:
#     json.dump(embedding_data, f, ensure_ascii=False, indent=4)

# print(f"Saved {len(embedding_data)} embeddings to pdf_embeddings.json")