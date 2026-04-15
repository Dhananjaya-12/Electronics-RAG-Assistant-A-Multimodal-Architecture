"""
jsonl_processor.py
==================
Streams meta_Electronics.jsonl and converts it into a structured JSON catalog
compatible with the existing RAG pipeline, while also carrying image URLs so
they can be stored in the FAISS metadata and shown in the Streamlit UI.

Output: chunks/electronics_catalog.json

Schema per product (same as product_catalog_categorized.json, extended):
{
  "categories":   [...],
  "sections":     {"Features": [...], "Description": [...], "Details": [...], "Ratings": [...]},
  "raw_text":     "...",
  "image_urls":   ["https://...large.jpg", "https://...hi_res.jpg"],
  "price":        "$49.99"  | null,
  "rating":       4.2       | null,
  "rating_count": 120       | null,
  "store":        "Brand"   | null
}
"""

import json
import os
import sys

# ── Configuration ──────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
JSONL_PATH   = os.path.join(BASE_DIR, "Data", "meta_Electronics.jsonl")
OUTPUT_DIR   = os.path.join(BASE_DIR, "chunks")
OUTPUT_PATH  = os.path.join(OUTPUT_DIR, "electronics_catalog.json")

MAX_RECORDS  = 50_000   # ← change this to index more products (embedding time scales linearly)
LOG_EVERY    = 5_000    # print progress every N records

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

def extract_image_urls(images: list) -> list[str]:
    """Return best-available image URLs (hi_res → large → thumb) per image slot."""
    urls = []
    for img in images:
        if not isinstance(img, dict):
            continue
        url = img.get("hi_res") or img.get("large") or img.get("thumb")
        if url and isinstance(url, str) and url.startswith("http"):
            urls.append(url)
    return urls


def build_sections(record: dict) -> dict:
    """Turn JSONL fields into named text sections."""
    sections: dict[str, list[str]] = {}

    # --- Features ---
    features = record.get("features") or []
    if isinstance(features, list) and features:
        sections["Features"] = [str(f).strip() for f in features if str(f).strip()]

    # --- Description ---
    description = record.get("description") or []
    if isinstance(description, str):
        description = [description]
    desc_lines = [str(d).strip() for d in description if str(d).strip()]
    if desc_lines:
        sections["Description"] = desc_lines

    # --- Details (key-value dict) ---
    details = record.get("details") or {}
    if isinstance(details, dict) and details:
        detail_lines = [f"{k}: {v}" for k, v in details.items() if k and v]
        if detail_lines:
            sections["Details"] = detail_lines

    # --- Rating info ---
    rating       = record.get("average_rating")
    rating_count = record.get("rating_number")
    price        = record.get("price")
    store        = record.get("store")

    rating_parts = []
    if rating is not None:
        rating_parts.append(f"Average Rating: {rating}")
    if rating_count is not None:
        rating_parts.append(f"Number of Ratings: {rating_count}")
    if price:
        rating_parts.append(f"Price: {price}")
    if store:
        rating_parts.append(f"Store: {store}")
    if rating_parts:
        sections["Ratings & Pricing"] = rating_parts

    return sections


def record_to_product(record: dict) -> tuple[str, dict] | tuple[None, None]:
    """
    Convert one JSONL record into (product_name, product_dict).
    Returns (None, None) if the record has no usable data.
    """
    title = (record.get("title") or "").strip()
    if not title:
        return None, None

    sections = build_sections(record)
    if not sections:
        return None, None

    raw_text = "\n".join(
        line
        for section_list in sections.values()
        for line in (section_list if isinstance(section_list, list) else [])
    )

    # Categories: prefer specific leaf categories, fall back to main_category
    cats = record.get("categories") or []
    if not cats:
        main = record.get("main_category")
        if main:
            cats = [main]

    # Normalise category names (lowercase, replace spaces/& with _)
    import re
    def norm(c):
        return re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_")
    categories = [norm(c) for c in cats if c][:5]  # keep up to 5 levels

    image_urls = extract_image_urls(record.get("images") or [])

    product_dict = {
        "categories":   categories,
        "sections":     sections,
        "raw_text":     raw_text,
        "image_urls":   image_urls,
        "price":        record.get("price"),
        "rating":       record.get("average_rating"),
        "rating_count": record.get("rating_number"),
        "store":        record.get("store"),
    }

    return title, product_dict


# ── Main streaming loop ────────────────────────────────────────────────────────

def process_jsonl():
    print(f"📂 Reading: {JSONL_PATH}")
    print(f"🔢 Max records: {MAX_RECORDS:,}")
    print(f"💾 Output:  {OUTPUT_PATH}")
    print("-" * 60)

    catalog: dict[str, dict] = {}
    skipped   = 0
    processed = 0
    duplicates = 0

    with open(JSONL_PATH, "r", encoding="utf-8", errors="replace") as fh:
        for line_num, line in enumerate(fh, start=1):
            if processed >= MAX_RECORDS:
                break

            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            title, product_dict = record_to_product(record)
            if title is None:
                skipped += 1
                continue

            # Handle duplicate titles by appending a suffix
            if title in catalog:
                duplicates += 1
                title = f"{title} (variant {duplicates})"

            catalog[title] = product_dict
            processed += 1

            if processed % LOG_EVERY == 0:
                print(f"  ✔ Processed {processed:>7,} products  |  skipped {skipped:,}", flush=True)

    print("-" * 60)
    print(f"✅ Done! Processed {processed:,} products  |  Skipped {skipped:,}  |  Duplicates renamed {duplicates:,}")
    print(f"📦 Total unique products in catalog: {len(catalog):,}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        json.dump(catalog, out, indent=2, ensure_ascii=False)

    print(f"💾 Saved → {OUTPUT_PATH}")
    return len(catalog)


if __name__ == "__main__":
    count = process_jsonl()
    sys.exit(0 if count > 0 else 1)
