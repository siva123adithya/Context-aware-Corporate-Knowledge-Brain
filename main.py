from typing import List, Dict
import os

import certifi
import numpy as np
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

from utils import extract_text_from_pdf, chunk_text

# ---------------- MongoDB Atlas Connection ----------------

# ⛔ IMPORTANT: replace this with your actual Atlas connection string.
# Use the one that already worked for you (from test_mongo.py / previous code).
MONGO_URI = (
    "mongodb+srv://adityasiva38_db_user:7Wkh0VYQjR3trYks@cluster0.3jzbt8w.mongodb.net/"
    "?appName=Cluster0"
)

client = MongoClient(
    MONGO_URI,
    tls=True,
    tlsCAFile=certifi.where(),
    serverSelectionTimeoutMS=5000,
)

db = client["opsmind_db"]
collection = db["sop_chunks"]

try:
    print("Databases:", client.list_database_names())
    print("✅ Connected to MongoDB Atlas successfully")
except Exception as e:
    print("❌ MongoDB connection error:")
    print(e)

# ---------------- FastAPI App Setup ----------------

app = FastAPI()

UPLOAD_FOLDER = "documents"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load embedding model once at startup
model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- Helper Functions ----------------

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def get_top_k_chunks(query: str, top_k: int = 3) -> List[Dict]:
    """
    1. Embed the query
    2. Fetch all chunks from MongoDB
    3. Compute similarity with each chunk
    4. Return top_k best matches as a list of dicts
    """
    # 1. Embed the query
    query_embedding = model.encode([query])[0]

    # 2. Fetch all stored chunks
    docs = list(
        collection.find(
            {},
            {
                "text": 1,
                "file_name": 1,
                "chunk_index": 1,
                "embedding": 1,
            },
        )
    )

    if not docs:
        return []

    # 3. Compute cosine similarity with each chunk
    scored: List[tuple] = []
    for d in docs:
        emb = np.array(d["embedding"], dtype=float)
        score = cosine_similarity(query_embedding, emb)
        scored.append((score, d))

    # 4. Sort and take top_k
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:top_k]

    # 5. Return a simplified list
    results: List[Dict] = []
    for score, d in top:
        results.append(
            {
                "score": float(score),
                "file_name": d.get("file_name"),
                "chunk_index": d.get("chunk_index"),
                "text": d.get("text"),
            }
        )
    return results


def build_prompt(question: str, chunks: List[Dict]) -> str:
    """
    Creates a single text prompt that:
    - Shows the SOP chunks as 'Context'
    - Instructs the model to answer ONLY from this context
    - Asks it to say 'I don't know' if answer isn't there
    - Asks it to cite file_name + chunk_index
    """
    context_parts = []
    for i, ch in enumerate(chunks):
        source_tag = (
            f"[Source {i + 1} | file={ch['file_name']} | chunk={ch['chunk_index']}]"
        )
        context_parts.append(source_tag + "\n" + ch["text"])

    context_block = "\n\n".join(context_parts)

    prompt = f"""
You are an Enterprise SOP Assistant. Answer ONLY using the context below.

CONTEXT:
{context_block}

RULES:
- If the answer is not clearly in the CONTEXT, reply exactly: "I don't know based on the SOPs I have."
- Do NOT make up any policies.
- At the end of your answer, list the sources you used like:
  Sources: [file=..., chunk=...]; [file=..., chunk=...]

USER QUESTION: {question}
"""
    return prompt.strip()


def call_llm(prompt: str) -> str:
    """
    TODO: Replace this with a real LLM API call (OpenAI / Gemini / etc.).
    For now, we just return the prompt preview so you can see it works end-to-end.
    """
    return "LLM not wired yet. Prompt I would send:\n\n" + prompt[:1500]


# ---------------- Pydantic Models ----------------

class SearchRequest(BaseModel):
    query: str
    top_k: int = 3  # how many chunks to return


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


# ---------------- Endpoints ----------------

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    1. Save uploaded PDF
    2. Extract text
    3. Chunk text
    4. Embed each chunk
    5. Store in MongoDB
    """
    try:
        # 1. Save PDF locally
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # 2. Extract text
        text = extract_text_from_pdf(file_path)
        if not text.strip():
            return {
                "error": "No text found in PDF. It might be a scanned or image-based PDF."
            }

        # 3. Chunk text
        chunks = chunk_text(text)

        # 4. Generate embeddings
        embeddings = model.encode(chunks)

        # 5. Store each chunk in MongoDB
        for i, chunk in enumerate(chunks):
            doc = {
                "file_name": file.filename,
                "chunk_index": i,
                "text": chunk,
                "embedding": embeddings[i].tolist(),
            }
            collection.insert_one(doc)

        return {"message": f"{file.filename} uploaded and processed successfully!"}

    except Exception as e:
        return {"error": str(e)}


@app.post("/search")
async def search_sop(req: SearchRequest):
    """
    Semantic search only.
    Returns top_k relevant chunks for a query.
    """
    # 1. Embed the user query
    query_embedding = model.encode([req.query])[0]

    # 2. Fetch all chunks from MongoDB
    docs = list(
        collection.find(
            {},
            {
                "text": 1,
                "file_name": 1,
                "chunk_index": 1,
                "embedding": 1,
            },
        )
    )

    if not docs:
        return {"results": [], "message": "No documents in index yet."}

    # 3. Compute cosine similarity
    scores: List[tuple] = []
    for d in docs:
        emb = np.array(d["embedding"], dtype=float)
        score = cosine_similarity(query_embedding, emb)
        scores.append((score, d))

    # 4. Sort by similarity and take top_k
    scores.sort(key=lambda x: x[0], reverse=True)
    top = scores[: req.top_k]

    # 5. Format results
    results = []
    for score, d in top:
        results.append(
            {
                "score": float(score),
                "file_name": d.get("file_name"),
                "chunk_index": d.get("chunk_index"),
                "text": d.get("text")[:500],  # preview first 500 chars
            }
        )

    return {"query": req.query, "results": results}


@app.post("/ask")
async def ask_sop(req: AskRequest):
    """
    Full RAG-style endpoint:
    1. Retrieve top_k relevant chunks
    2. Build a prompt with context
    3. Call LLM
    4. Return answer + source metadata
    """
    # 1. Retrieve top-k relevant chunks
    top_chunks = get_top_k_chunks(req.question, req.top_k)

    if not top_chunks:
        return {
            "question": req.question,
            "answer": "I don't know based on the SOPs I have. (No documents indexed yet.)",
            "sources": [],
        }

    # 2. Build prompt with context
    prompt = build_prompt(req.question, top_chunks)

    # 3. Call LLM
    answer = call_llm(prompt)

    # 4. Return answer + source summaries
    source_summaries = [
        {
            "file_name": ch["file_name"],
            "chunk_index": ch["chunk_index"],
            "score": ch["score"],
            "preview": ch["text"][:200],
        }
        for ch in top_chunks
    ]

    return {
        "question": req.question,
        "answer": answer,
        "sources": source_summaries,
    }
