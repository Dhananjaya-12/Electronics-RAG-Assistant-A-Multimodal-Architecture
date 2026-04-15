"""
embeddings.py (Optimized for Retrieval)
=============
Builds FAISS vector index from the merged product catalog.

Key Improvements for Retrieval Quality:
1. Product Title Injection: Every chunk now begins with "Product: [Name] | Section: [Section] | ".
   This ensures that product name matches correctly even if they aren't in the sub-text.
2. Recursive Chunking: Large sections are split into smaller pieces (max 800 chars) with 
   200 char overlap to avoid truncation by the embedding model.
3. Batch Processing: Efficiently handles 160k+ chunks.
"""

import faiss
import numpy as np
import pickle
import json
import os
import re

from sentence_transformers import SentenceTransformer

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
CHUNKS_DIR     = os.path.join(BASE_DIR, "chunks")
OUTPUT_DIR     = os.path.join(BASE_DIR, "vector_store")

GOOGLE_PATH    = os.path.join(CHUNKS_DIR, "product_catalog_categorized.json")
ELEC_PATH      = os.path.join(CHUNKS_DIR, "electronics_catalog.json")

INDEX_FILE     = os.path.join(OUTPUT_DIR, "product_chunks.index")
META_FILE      = os.path.join(OUTPUT_DIR, "product_chunks_metadata.pkl")

EMBED_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE     = 512

CHUNK_MAX_CHARS = 800  # ~200-300 tokens, well within the 512 model limit
CHUNK_OVERLAP   = 200

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Load catalog(s) ───────────────────────────────────────────────────────────

def load_catalog(path: str) -> dict:
    if not os.path.exists(path):
        print(f"  ⚠️  File not found: {path}")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

print("📂 Loading catalogs...")
google_data = load_catalog(GOOGLE_PATH)
elec_data   = load_catalog(ELEC_PATH)

print(f"  📗 Google products:       {len(google_data):>7,}")
print(f"  📘 Electronics products:  {len(elec_data):>7,}")

merged: dict = {}
for name, info in google_data.items():
    merged[name] = {"source": "google", **info}

for name, info in elec_data.items():
    key = f"[Electronics] {name}" if name in merged else name
    merged[key] = {"source": "electronics", **info}

# ── Text Splitting Helper ─────────────────────────────────────────────────────

def split_text(text: str, max_chars: int, overlap: int) -> list[str]:
    """Simple sliding window splitting for large text blocks."""
    if not text or len(text) <= max_chars:
        return [text]
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= len(text):
            break
        start += (max_chars - overlap)
    return chunks

# ── Build chunks ───────────────────────────────────────────────────────────────

print("\n🧩 Building and splitting text chunks...")
chunks: list[dict] = []

for product_name, info in merged.items():
    categories  = info.get("categories", [])
    image_urls  = info.get("image_urls", [])
    price       = info.get("price")
    rating      = info.get("rating")
    rating_count= info.get("rating_count")
    store       = info.get("store")
    source      = info.get("source", "unknown")
    primary_cat = categories[0] if categories else "uncategorized"
    sections    = info.get("sections", {})

    for section, texts in sections.items():
        # Combine list into string
        if isinstance(texts, list):
            full_section_text = "\n".join(str(t) for t in texts if str(t).strip())
        else:
            full_section_text = str(texts or "")

        if not full_section_text.strip():
            continue

        # Split long sections
        sub_chunks = split_text(full_section_text, CHUNK_MAX_CHARS, CHUNK_OVERLAP)

        for i, sub_text in enumerate(sub_chunks):
            # 💡 KEY FIX: Prepend Product and Section to the embedded text
            # This makes the retrieval MUCH more accurate for product names.
            metadata_prefix = f"Product: {product_name} | Section: {section} | "
            embedded_text   = metadata_prefix + sub_text

            chunks.append({
                "product_name":  product_name,
                "category":      primary_cat,
                "section_name":  section,
                "chunk_text":    sub_text,       # Store raw text for LLM context
                "embedded_text": embedded_text,  # We'll embed this
                "image_urls":    image_urls,
                "price":         price,
                "rating":        rating,
                "rating_count":  rating_count,
                "store":         store,
                "source":        source,
                "chunk_id":      i
            })

print(f"  ✅ Total chunks prepared: {len(chunks):,}")

# ── Generate embeddings (batched) ─────────────────────────────────────────────

print(f"\n🤖 Loading embedding model: {EMBED_MODEL}")
model = SentenceTransformer(EMBED_MODEL)

# Use embedded_text which includes the title!
texts_to_embed = [c["embedded_text"] for c in chunks]
print(f"🔢 Encoding {len(texts_to_embed):,} chunks in batches of {BATCH_SIZE}...")

all_embeddings = []
total = len(texts_to_embed)
for start in range(0, total, BATCH_SIZE):
    batch = texts_to_embed[start : start + BATCH_SIZE]
    embs  = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
    all_embeddings.append(embs)
    done = min(start + BATCH_SIZE, total)
    if done % (BATCH_SIZE * 10) == 0 or done == total:
        print(f"  encoded {done:>7,} / {total:,} ...", end="\r", flush=True)

print()
embeddings = np.vstack(all_embeddings).astype("float32")
print(f"✅ Embedding matrix shape: {embeddings.shape}")

# ── Build FAISS index ─────────────────────────────────────────────────────────

print("\n📐 Building FAISS index...")
dim   = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)
faiss.write_index(index, INDEX_FILE)
print(f"  💾 Index saved  → {INDEX_FILE}")

# ── Save metadata ─────────────────────────────────────────────────────────────

# Cleanup before saving (don't need embedded_text in metadata, keep it lean)
for c in chunks:
    c.pop("embedded_text", None)

with open(META_FILE, "wb") as f:
    pickle.dump(chunks, f)
print(f"  💾 Metadata saved → {META_FILE}")

print("\n🎉 All done! Retrieval should now be much more accurate.")
