import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

# === Load FAISS and metadata ===
INDEX_PATH = r"C:\Users\MSIS\Desktop\RAG_Product_Catalog\vector_store\product_chunks.index"
META_PATH = r"C:\Users\MSIS\Desktop\RAG_Product_Catalog\vector_store\product_chunks_metadata.pkl"

index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "rb") as f:
    chunks = pickle.load(f)

# === Load model ===
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# === Search query ===
query = "smart phones with excellent cameras"
query_emb = model.encode([query], convert_to_numpy=True).astype("float32")

D, I = index.search(query_emb, k=5)

print("🔎 Top results:")
for idx in I[0]:
    result = chunks[idx]
    print(f"- {result['product_name']} ({result['section_name']}) [{result['category']}]")
    print(result["chunk_text"][:150], "...\n")
