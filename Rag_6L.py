import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from langchain_community.document_loaders import CSVLoader
from langchain_core.documents import Document
# 1. New Import for Gemini
# from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pymilvus import MilvusClient
import numpy as np
import math
from pymilvus import model

# Configuration
# Replace with your actual key or set as environment variable

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not set in environment")

CSV_PATH = r"/home/ec2-user/fusion_engine/rutvik/jewellery_data_with_category_and_paths_42k_final.csv"
MILVUS_DIR = "/home/ec2-user/fusion_engine/rutvik/milvus_store"
os.makedirs(MILVUS_DIR, exist_ok=True)
MILVUS_DB_PATH = os.path.join(MILVUS_DIR, "milvus_jewellery_42k.db")
COLLECTION_NAME = "jewellery_collection"
# 2. Updated dimension for Gemini (text-embedding-004)
# GEMINI_EMBEDDING_DIMENSION = 768
GEMINI_EMBEDDING_DIMENSION = 3072

BASE_IMAGE_PATH = "/home/ec2-user/fusion_engine/categorised_clean_v2"
CATEGORIES = ["Bangle", "Ring", "Necklace", "Earring", "Pendant","Bracelet"]

embedding_model = model.dense.GeminiEmbeddingFunction(
    model_name="gemini-embedding-001",
    api_key=GOOGLE_API_KEY
)

# 3. Initialize Gemini embedding model
# embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

def load_and_process_documents(csv_path):
    """Load CSV and process documents, extracting image_path to metadata."""
    loader = CSVLoader(file_path=csv_path)
    documents = loader.load()
    print(f"Loaded documents: {len(documents)}")

    processed_docs = []
    for doc in documents:
        lines = doc.page_content.split("\n")
        content_lines = []
        image_path = None

        for line in lines:
            if line.startswith("image_path:"):
                image_path = line.split("image_path:", 1)[1].strip()
            else:
                content_lines.append(line)

        # Update metadata with image_path
        metadata = dict(doc.metadata)
        metadata["image_path"] = image_path

        processed_docs.append(Document(
            page_content="\n".join(content_lines),
            metadata=metadata
        ))

    return processed_docs


# def create_milvus_collection(client, collection_name, dimension=384):
#     """Create or recreate Milvus collection."""
#     if client.has_collection(collection_name=collection_name):
#         client.drop_collection(collection_name=collection_name)

#     client.create_collection(
#         collection_name=collection_name,
#         dimension=dimension,
#         # Using default COSINE similarity metric
#     )
#     print(f"Milvus collection '{collection_name}' created!")

def create_milvus_collection(client, collection_name, dimension=GEMINI_EMBEDDING_DIMENSION):
    """Create or recreate Milvus collection."""
    if client.has_collection(collection_name=collection_name):
        client.drop_collection(collection_name=collection_name)

    client.create_collection(
        collection_name=collection_name,
        dimension=dimension,
    )
    print(f"Milvus collection '{collection_name}' created with dimension {dimension}!")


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



# # 2. Add error handling
# def insert_documents_to_milvus(client, collection_name, documents, embedding_model):
#     data = []

#     for idx, doc in enumerate(documents):
#         if idx % 100 == 0:
#             print(f"Processing document {idx}/{len(documents)}...")

#         raw_embedding = embedding_model.encode_queries(doc.page_content)

#         # ✅ normalize to list[float]
#         embedding = normalize_embedding(raw_embedding)

#         if len(embedding) != GEMINI_EMBEDDING_DIMENSION:
#             raise ValueError(
#                 f"Dim mismatch: got {len(embedding)} expected {GEMINI_EMBEDDING_DIMENSION}"
#             )

#         entry = {
#             "id": idx,
#             "vector": embedding,
#             "text": doc.page_content,
#             "image_path": doc.metadata.get("image_path", "")
#         }
#         data.append(entry)

#     result = client.insert(collection_name=collection_name, data=data)
#     print(f"Inserted {result['insert_count']} documents into Milvus!")
#     return result

from tqdm import tqdm

def insert_documents_to_milvus(client, collection_name, documents, embedding_model, batch_size=256):
    data_batch = []
    total_inserted = 0

    pbar = tqdm(total=len(documents), desc="Embedding + Inserting", unit="doc")

    for idx, doc in enumerate(documents):
        raw_embedding = embedding_model.encode_queries(doc.page_content)

        # ✅ normalize to list[float]
        embedding = normalize_embedding(raw_embedding)

        if len(embedding) != GEMINI_EMBEDDING_DIMENSION:
            raise ValueError(
                f"Dim mismatch: got {len(embedding)} expected {GEMINI_EMBEDDING_DIMENSION}"
            )

        entry = {
            "id": idx,
            "vector": embedding,
            "text": doc.page_content,
            "image_path": doc.metadata.get("image_path", "")
        }

        data_batch.append(entry)
        pbar.update(1)

        # ✅ Insert batch
        if len(data_batch) >= batch_size:
            result = client.insert(collection_name=collection_name, data=data_batch)
            total_inserted += result["insert_count"]
            pbar.set_postfix(inserted=total_inserted, batch=batch_size)
            data_batch = []

    # ✅ Insert remaining docs
    if data_batch:
        result = client.insert(collection_name=collection_name, data=data_batch)
        total_inserted += result["insert_count"]
        pbar.set_postfix(inserted=total_inserted, batch=len(data_batch))

    pbar.close()

    print(f"\n✅ Done! Total inserted = {total_inserted}")
    return {"insert_count": total_inserted}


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


def display_results(df):
    """Display search results with images."""
    for i, row in df.iterrows():
        print(f"\n{row.get('Photo number', 'N/A')} — {row.get('Product Description', 'N/A')}")
        print(f"Image Path: {row['image_path']}")
        print(f"Distance Score: {row.get('distance', 'N/A'):.4f}")

        if row["image_path"] and os.path.exists(row["image_path"]):
            img = Image.open(row["image_path"])
            plt.figure(figsize=(6, 6))
            plt.imshow(img)
            plt.axis("off")
            plt.title(f"{row.get('Photo number', 'N/A')}")
            plt.show()
        else:
            print(" Image not found")


if __name__ == "__main__":
    # 1: Load and process documents
    print("\n" + "="*50)
    print("STEP 1: Loading and Processing Documents")
    print("="*50)
    documents = load_and_process_documents(CSV_PATH)
    # documents = documents[:50]

    # 2: Initialize Milvus client
    print("\n" + "="*50)
    print("STEP 2: Initializing Milvus Client")
    print("="*50)
    client = MilvusClient(MILVUS_DB_PATH)

    # 3: Create collection
    print("\n" + "="*50)
    print("STEP 3: Creating Milvus Collection")
    print("="*50)
    # sentence-transformers/all-MiniLM-L6-v2 produces 384-dimensional embeddings
    create_milvus_collection(client, COLLECTION_NAME, dimension=GEMINI_EMBEDDING_DIMENSION)


    # 4: Insert documents
    print("\n" + "="*50)
    print("STEP 4: Inserting Documents into Milvus")
    print("="*50)
    insert_documents_to_milvus(client, COLLECTION_NAME, documents, embedding_model, batch_size=512)

    # 5: Perform search
    print("\n" + "="*50)
    print("STEP 5: Performing Search")
    print("="*50)
    query = "Metro style half sets in stone category"
    print(f"Query: {query}")

    results = search_milvus(client, COLLECTION_NAME, query, embedding_model, k=3)

    # Step 6: Display results
    print("\n" + "="*50)
    print("STEP 6: Processing and Displaying Results")
    print("="*50)
    df = results_to_dataframe(results)
    print("\nResults DataFrame:")
    print(df[['Photo number', 'Product Description', 'distance']].head())

    # Display images
    display_results(df)
