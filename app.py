"""
app.py
======
Flask backend API for the RAG Electronics Product Catalog.
Exposes endpoints for the React frontend interface.
"""

import os
from io import BytesIO
from PIL import Image
from flask import Flask, request, jsonify, render_template

from llm_reasnor import answer_query, retrieve_by_image, category_to_products, TOP_K

app = Flask(__name__, static_folder='static', template_folder='templates')

@app.route("/")
def index():
    return render_template("index.html")

# ── Startup tasks ─────────────────────────────────────────────────────────────
from image_search import preload_model
preload_model()


# ── Utility ───────────────────────────────────────────────────────────────────

def jsonify_result(result: dict) -> dict:
    """Format the backend output securely for the frontend."""
    return {
        "answer": result.get("answer", ""),
        "source": result.get("source", "unknown"),
        "caption": result.get("caption"),
        "search_query": result.get("search_query"),
        "retrieved": [
            {
                "product_name": r["product_name"],
                "section_name": r["section_name"],
                "category": r["category"],
                "chunk_text": r["chunk_text"],
                "score": r["score"],
                "image_urls": r.get("image_urls", []),
                "price": r.get("price"),
                "rating": r.get("rating"),
                "rating_count": r.get("rating_count"),
                "store": r.get("store"),
                "source": r.get("source"),
            }
            for r in result.get("retrieved", [])
        ]
    }


# ── API Endpoints ─────────────────────────────────────────────────────────────

@app.route("/api/categories", methods=["GET"])
def get_categories():
    """Returns available product categories."""
    sorted_cats = sorted(category_to_products.keys())
    return jsonify({"categories": sorted_cats})


@app.route("/api/search", methods=["POST"])
def text_search():
    """
    Handles natural language queries.
    JSON Payload:
      query (str): The search query
      top_k (int): Number of chunks to retrieve (default: TOP_K)
      category (str): Optional category filter
      system_prompt (str): Optional custom LLM prompt
    """
    data = request.json or {}
    query = data.get("query", "").strip()
    
    if not query:
        return jsonify({"error": "Empty query"}), 400

    top_k = data.get("top_k", TOP_K)
    category = data.get("category")
    if category == "(none)":
        category = None
        
    system_prompt = data.get("system_prompt")
    if not system_prompt or not system_prompt.strip():
        system_prompt = None

    try:
        result = answer_query(
            query=query,
            system_prompt=system_prompt,
            top_k=top_k,
            category=category,
        )
        return jsonify(jsonify_result(result))
    except Exception as e:
        return jsonify({"error": f"Search failed: {str(e)}"}), 500


@app.route("/api/search/image", methods=["POST"])
def image_search():
    """
    Handles image-based visual search via BLIP.
    Form Payload:
      image (File): The uploaded JPG/PNG image
      top_k (int): Number of chunks to retrieve (default: TOP_K)
      category (str): Optional category filter
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    top_k = int(request.form.get("top_k", TOP_K))
    category = request.form.get("category")
    if category in ["", "(none)", "undefined", "null"]:
        category = None

    try:
        image_bytes = file.read()
        pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        
        result = retrieve_by_image(
            pil_image=pil_image,
            top_k=top_k,
            category=category,
        )
        return jsonify(jsonify_result(result))
    except Exception as e:
        return jsonify({"error": f"Image processing failed: {str(e)}"}), 500


@app.route("/api/status", methods=["GET"])
def status():
    """Simple healthcheck."""
    return jsonify({
        "status": "online",
        "hf_token_set": bool(os.getenv("HF_TOKEN"))
    })


if __name__ == "__main__":
    app.run(debug=False, port=5000)
