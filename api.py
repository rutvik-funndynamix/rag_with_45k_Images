import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pymilvus import MilvusClient, model
from typing import List, Dict, Any
import pandas as pd
import numpy as np
import math
import os
# =========================
# CONFIG
# =========================
MILVUS_DIR = "/home/ec2-user/fusion_engine/rutvik/milvus_store"
COLLECTION_NAME = "jewellery_collection"
MILVUS_DB_PATH = os.path.join(MILVUS_DIR, "milvus_jewellery_42k.db")
BASE_IMAGE_PATH = "/home/ec2-user/fusion_engine/categorised_clean_v2"
CATEGORIES = ["Bangle", "Ring", "Necklace", "Earring", "Pendant","Bracelet"]
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not set in environment")

# =========================
# INITIALIZE APP
# =========================
app = FastAPI(title="Jewellery Search API")

# Global variables for client and model
client = None
embedding_model = None

# =========================
# MODELS
# =========================
class SearchRequest(BaseModel):
    query: str
    k: int = 3

class SearchResult(BaseModel):
    image_path: str

@app.on_event("startup")
async def startup_event():
    global client, embedding_model

    # Check if DB exists
    if not os.path.exists(MILVUS_DB_PATH):
        raise FileNotFoundError(f"Milvus DB file not found at: {MILVUS_DB_PATH}")

    # Initialize embedding model
    embedding_model = model.dense.GeminiEmbeddingFunction(
            model_name="gemini-embedding-001",
            api_key=GOOGLE_API_KEY
        )

    # Connect to Milvus
    client = MilvusClient(MILVUS_DB_PATH)
    print("✅ Milvus client initialized successfully")




def normalize_embedding(emb):
    """
    Return strict list[float] of finite values.
    Works for ndarray / nested lists / etc.
    """
    arr = np.array(emb, dtype=np.float32).ravel()

    # Convert to python float + replace NaN/Inf
    out = []
    for x in arr:
        fx = float(x)
        if not math.isfinite(fx):
            fx = 0.0
        out.append(fx)

    return out

def search_milvus(client, collection_name, query, embedding_model, k=3):
    raw_query_embedding = embedding_model.encode_queries(query)
    query_vector = normalize_embedding(raw_query_embedding)

    # ✅ debug check (optional)
    # print(type(query_vector[0]), query_vector[0], len(query_vector))

    results = client.search(
        collection_name=collection_name,
        data=[query_vector],
        limit=k,
        output_fields=["text", "image_path"]
    )
    return results[0]



def find_image_path(photo_number, base_path=BASE_IMAGE_PATH, categories=CATEGORIES):
    """Find image path by searching through category folders."""
    filename = f"{photo_number}.jpg"

    for category in categories:
        full_path = os.path.join(base_path, category, filename)
        if os.path.exists(full_path):
            return full_path

    return None


def results_to_dataframe(results):
    """Convert Milvus search results to pandas DataFrame."""
    rows = []

    for result in results:
        row_dict = {}

        # Parse text content into key-value pairs
        text_content = result['entity'].get('text', '')
        for line in text_content.split("\n"):
            if ":" in line:
                key, value = line.split(":", 1)
                row_dict[key.strip()] = value.strip()

        # Add image path from metadata
        stored_image_path = result['entity'].get('image_path', '')

        # If image path not in metadata, try to find it using photo number
        if not stored_image_path or not os.path.exists(stored_image_path):
            photo_no = row_dict.get("Photo number")
            if photo_no:
                stored_image_path = find_image_path(photo_no)

        row_dict["image_path"] = stored_image_path
        row_dict["distance"] = result.get('distance', 0)

        rows.append(row_dict)

    return pd.DataFrame(rows)

# =========================
# ENDPOINTS
# =========================
@app.get("/")
async def root():
    return {
        "message": "Jewellery Search API",
        "endpoints": {
            "/search": "POST - Search for jewellery items",
            "/health": "GET - Health check"
        }
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "milvus_connected": client is not None
    }

@app.post("/search", response_model=List[SearchResult])
async def search(request: SearchRequest):
    """
    Search for jewellery items based on query text

    - **query**: Search query (e.g., "silver bengal category")
    - **k**: Number of results to return (default: 3)
    """
    if client is None or embedding_model is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        # Perform search
        results = search_milvus(
            client=client,
            collection_name=COLLECTION_NAME,
            query=request.query,
            embedding_model=embedding_model,
            k=request.k
        )

        # Convert to DataFrame
        df = results_to_dataframe(results)

        # Convert to response format
        response = []
        for _, row in df.iterrows():
            response.append(SearchResult(
                image_path=row["image_path"]
            ))
        print("response:",response)
        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =========================
# RUN (if executed directly)
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
