"""
llm_reasnor.py
==============
Core RAG engine:
  - Loads FAISS index + metadata
  - Retrieves top-k relevant chunks (with image_urls, price, rating)
  - Calls HuggingFace LLM via OpenAI-compatible API
  - Falls back to structured local response when API is unavailable
  - retrieve_by_image(): image → BLIP caption → FAISS retrieval
"""

import os
import re
import json
import pickle

import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from openai import OpenAI

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))

HF_TOKEN   = os.getenv("HF_TOKEN")
HF_MODEL   = "meta-llama/Llama-3.2-3B-Instruct:novita"

INDEX_PATH = os.path.join(BASE_DIR, "vector_store", "product_chunks.index")
META_PATH  = os.path.join(BASE_DIR, "vector_store", "product_chunks_metadata.pkl")

TOP_K             = 7
EMBED_MODEL_NAME  = "sentence-transformers/all-MiniLM-L6-v2"

# ── Load resources ─────────────────────────────────────────────────────────────
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
index       = faiss.read_index(INDEX_PATH)

with open(META_PATH, "rb") as f:
    chunks = pickle.load(f)

# Precompute category → products mapping
category_to_products: dict[str, set] = {}
for c in chunks:
    cat = c.get("category", "uncategorized")
    category_to_products.setdefault(cat, set()).add(c["product_name"])

# ── HuggingFace API client ─────────────────────────────────────────────────────
_hf_client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)

# ── Prompt builders ────────────────────────────────────────────────────────────

def build_prompt(system_prompt: str, retrieved_chunks: list, question: str,
                 max_context_chars: int = 4000) -> str:
    """Build the user-turn content for the LLM."""
    ctx_parts = []
    total = 0
    for r in retrieved_chunks:
        rating_str = f"  Rating: {r.get('rating','N/A')} ({r.get('rating_count','?')} reviews)" if r.get("rating") else ""
        price_str  = f"  Price: {r.get('price','N/A')}" if r.get("price") else ""
        part = (
            f"[{r['product_name']} - {r['section_name']}]{rating_str}{price_str}\n"
            f"{r['chunk_text']}\n"
        )
        if total + len(part) > max_context_chars:
            break
        ctx_parts.append(part)
        total += len(part)

    context = "\n".join(ctx_parts) if ctx_parts else "No relevant context found."

    user_content = f"""## Retrieved Product Documentation:
{context}

## User Query:
{question}

## Instructions:
1. Analyse the query carefully
2. Use ONLY the provided context — never fabricate
3. Cite sources as [Product - Section]
4. Use MARKDOWN TABLES for spec/price comparisons, bullet points for features
5. If info is missing, say so clearly

Provide your answer now."""
    return user_content


def call_hf_llm(system_prompt: str, retrieved_chunks: list, question: str) -> str:
    try:
        user_prompt = build_prompt(system_prompt, retrieved_chunks, question)
        completion  = _hf_client.chat.completions.create(
            model=HF_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=768,
        )
        return completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️  API error, using fallback: {e}")
        return create_structured_fallback(retrieved_chunks, question)


def create_structured_fallback(retrieved_chunks: list, question: str) -> str:
    """Structured fallback when the LLM API is unavailable."""
    if not retrieved_chunks:
        return (
            "I couldn't find relevant information to answer your question. "
            "Please try rephrasing or ask about a different product."
        )

    response_parts = ["Based on the product documentation, here's what I found:\n"]

    products: dict[str, list] = {}
    for chunk in retrieved_chunks[:5]:
        prod = chunk["product_name"]
        products.setdefault(prod, []).append(chunk)

    for product, chunks_list in products.items():
        response_parts.append(f"\n**{product}:**")
        meta = chunks_list[0]
        if meta.get("price"):
            response_parts.append(f"  💰 Price: {meta['price']}")
        if meta.get("rating"):
            response_parts.append(f"  ⭐ Rating: {meta['rating']} ({meta.get('rating_count','?')} reviews)")
        for chunk in chunks_list:
            section = chunk["section_name"]
            text    = chunk["chunk_text"][:400]
            response_parts.append(f"\n• **{section}:**")
            response_parts.append(f"  {text}")
            response_parts.append(f"  *[Source: {product} - {section}]*")

    response_parts.append(
        "\n\n💡 **Note:** This is a simplified response. "
        "For detailed analysis, ensure the LLM model is properly loaded."
    )
    response_parts.append("\n**Would you like to know more about any specific aspect?**")
    return "\n".join(response_parts)


# ── Retrieval ──────────────────────────────────────────────────────────────────

def retrieve(query: str, top_k: int = TOP_K, category: str | None = None) -> list[dict]:
    """Embed query and return top-k matching chunks, including image_urls."""
    q_emb = embed_model.encode([query], convert_to_numpy=True).astype("float32")

    if category:
        D, I = index.search(q_emb, k=min(500, index.ntotal))
        hits = []
        for j, idx in enumerate(I[0]):
            if len(hits) >= top_k:
                break
            if idx < 0 or idx >= len(chunks):
                continue
            if chunks[idx].get("category") == category:
                hits.append((int(idx), float(D[0][j])))
        # If not enough category hits, fall back to global top-k
        if len(hits) < top_k:
            D2, I2 = index.search(q_emb, k=top_k)
            hits = [(int(i), float(D2[0][j])) for j, i in enumerate(I2[0])]
    else:
        D, I = index.search(q_emb, k=top_k)
        hits = [(int(i), float(D[0][j])) for j, i in enumerate(I[0])]

    results = []
    for idx, dist in hits:
        if idx < 0 or idx >= len(chunks):
            continue
        meta = chunks[idx]
        results.append({
            "product_name":  meta["product_name"],
            "section_name":  meta["section_name"],
            "category":      meta.get("category", "uncategorized"),
            "chunk_text":    meta["chunk_text"],
            "score":         float(dist),
            # ── New: image and product metadata ──
            "image_urls":    meta.get("image_urls", []),
            "price":         meta.get("price"),
            "rating":        meta.get("rating"),
            "rating_count":  meta.get("rating_count"),
            "store":         meta.get("store"),
            "source":        meta.get("source", "unknown"),
        })
    return results


# ── Catalog helpers ────────────────────────────────────────────────────────────

def handle_catalog_question(query: str) -> str | None:
    """Quick local handler for simple catalog listing queries without LLM."""
    query_lower = query.lower()

    if re.search(r"\b(list|show|what|all)\b.*\b(products?|items?)\b", query_lower):
        all_products = sorted(set(c["product_name"] for c in chunks))
        return f"Available products ({len(all_products):,}):\n" + "\n".join(f"- {p}" for p in all_products[:200])

    if re.search(r"\b(list|show|what|all)\b.*\b(categor|type)\w*\b", query_lower):
        cats = sorted(category_to_products.keys())
        return f"Product categories ({len(cats)}):\n" + "\n".join(f"- {c}" for c in cats)

    return None


# ── System prompt ──────────────────────────────────────────────────────────────

DEFAULT_SYSTEM_PROMPT = """\
**HEADER: Your Role**
You are an intelligent RAG (Retrieval-Augmented Generation) assistant specialised in electronics and consumer products. Your catalogue covers both **Google Store products** (Pixel phones, Nest smart home, Fitbit, etc.) and a broad **Amazon Electronics** catalogue (headphones, cameras, smart TVs, accessories, and more).

**BODY: Core Responsibilities**

1. **Query Understanding & Relevance Filtering**
   - Understand precisely what the user is asking for
   - Use ONLY the retrieved documentation — never fabricate specs or prices
   - Discard irrelevant chunks even if they appear in results

2. **Product Information** (specs, features, pricing)
   - Present specs in MARKDOWN TABLE format
   - Include: price, rating, features, and key specs
   - Always cite [Product - Section]

3. **Comparative Analysis**
   - Use comparison tables with products as columns
   - Highlight key differences in bold

4. **Image Awareness**
   - Product images are shown in the UI alongside retrieved results
   - Reference product visuals when relevant ("As shown in the product image...")

5. **Response Formatting**
   - Tables → specs, comparisons, pricing
   - Bullet points → features, benefits
   - Numbered lists → steps, ranked items

**TAIL: Quality & Engagement**
- Self-verify every fact against retrieved context
- Summarise briefly for long answers
- Suggest relevant follow-up questions
- NEVER hallucinate prices, specs, or availability

**CRITICAL**: Only answer what is asked. State clearly when information is not in the retrieved context.\
"""


# ── Public interface ───────────────────────────────────────────────────────────

def answer_query(query: str, system_prompt: str | None = None,
                 top_k: int = TOP_K, category: str | None = None) -> dict:
    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM_PROMPT

    direct = handle_catalog_question(query)
    if direct:
        return {"answer": direct, "source": "local_metadata", "retrieved": []}

    retrieved = retrieve(query, top_k=top_k, category=category)
    text      = call_hf_llm(system_prompt, retrieved, query)
    return {"answer": text, "source": "llm", "retrieved": retrieved}


def retrieve_by_image(pil_image, top_k: int = TOP_K,
                      category: str | None = None) -> dict:
    """
    Image-based product search.

    1. Generates a natural-language caption from *pil_image* using BLIP.
    2. Uses that caption as the retrieval query against the FAISS index.
    3. Calls the LLM to produce a structured answer.

    Returns
    -------
    dict with keys:
      answer      - LLM-generated answer string
      caption     - detected image description shown to the user
      search_query- actual text sent to FAISS
      retrieved   - list of retrieved chunk dicts
      source      - "image_search"
    """
    from image_search import image_to_search_query  # lazy import avoids startup delay

    caption, search_query = image_to_search_query(pil_image)

    # If captioning failed completely, return early
    if caption.startswith("[Image captioning unavailable"):
        return {
            "answer": (
                "⚠️ Image captioning is currently unavailable. "
                "Please try a text search instead."
            ),
            "caption": caption,
            "search_query": "",
            "retrieved": [],
            "source": "image_search",
        }

    retrieved  = retrieve(search_query, top_k=top_k, category=category)
    system_p   = DEFAULT_SYSTEM_PROMPT
    image_note = (
        f"The user performed an IMAGE SEARCH. "
        f"The detected product description is: '{caption}'. "
        f"Find and describe matching products from the retrieved context."
    )
    text = call_hf_llm(system_p, retrieved, image_note)

    return {
        "answer":       text,
        "caption":      caption,
        "search_query": search_query,
        "retrieved":    retrieved,
        "source":       "image_search",
    }