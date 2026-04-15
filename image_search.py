"""
image_search.py
===============
Image-to-text captioning module for the RAG Electronics Product Catalog.

Uses Salesforce BLIP (Bootstrapping Language-Image Pre-training) to convert
an uploaded product photo into a natural-language description, which is then
fed into the existing FAISS retrieval pipeline.

Fixes applied (v2):
  1. Conditioned captioning  — BLIP is primed with "a product:" prefix so it
     describes the *product*, not the background/scene.
  2. Centre-crop pre-processing — strips busy borders before captioning.
  3. Background-word filter   — removes colour/scene words that pollute the
     search query (e.g. "white", "wooden table", "background").
  4. Dual-pass captioning      — runs BLIP conditioned + unconditioned and
     picks whichever caption scores more electronics keywords.

No external API key required — model runs fully locally on CPU/GPU.
"""

import re
import threading
from functools import lru_cache
from typing import Optional

from PIL import Image

# ── Lazy model loading (thread-safe singleton) ────────────────────────────────

_model_lock = threading.Lock()
_processor = None
_model = None
_model_error: Optional[str] = None

BLIP_MODEL_NAME = "Salesforce/blip-image-captioning-base"


def _load_model():
    """Load BLIP processor and model once; thread-safe."""
    global _processor, _model, _model_error
    if _processor is not None or _model_error is not None:
        return

    with _model_lock:
        if _processor is not None or _model_error is not None:
            return
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            import torch

            print(f"🔄 Loading BLIP model: {BLIP_MODEL_NAME} …")
            _processor = BlipProcessor.from_pretrained(BLIP_MODEL_NAME)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _model = BlipForConditionalGeneration.from_pretrained(
                BLIP_MODEL_NAME
            ).to(device)
            _model.eval()
            print(f"✅ BLIP model loaded on {device}")
        except Exception as e:
            _model_error = str(e)
            print(f"❌ Failed to load BLIP model: {e}")


# ── Electronics-domain stop-words (improve caption clarity) ──────────────────

_STOP_PHRASES = [
    "a picture of", "an image of", "a photo of", "a close up of",
    "a close-up of", "a view of", "a shot of",
]

_ELECTRONICS_BOOST_RE = re.compile(
    r"\b(headphones?|earbuds?|earphones?|speaker|laptop|tablet|phone|smartphone|"
    r"camera|keyboard|mouse|monitor|tv|television|watch|smartwatch|router|"
    r"charger|cable|drone|printer|scanner|projector|gaming|console|controller|"
    r"pixel|nest|fitbit|chromecast|bluetooth|wireless|noise.cancel\w*)\b",
    re.IGNORECASE,
)

# Background / scene words that pollute the search query when the model
# captures the surroundings rather than the product itself.
_BACKGROUND_WORDS = {
    # colours often describing background surfaces
    "white", "black", "grey", "gray", "beige", "cream", "brown", "silver",
    "red", "blue", "green", "yellow", "orange", "purple", "pink",
    # surfaces / scene elements
    "table", "desk", "shelf", "shelves", "surface", "background", "wall",
    "floor", "wooden", "wood", "plastic", "metal", "marble", "glass",
    "counter", "countertop", "studio", "room", "indoor", "display",
    # generic non-product descriptors
    "object", "item", "thing", "product", "piece", "device",
    # lighting / photo terms
    "light", "bright", "dark", "shadow", "clean", "plain", "simple",
}

# Build a regex that matches any of the background words as whole words
_BG_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in _BACKGROUND_WORDS) + r")\b",
    re.IGNORECASE,
)


# ── Image pre-processing ──────────────────────────────────────────────────────

def _preprocess_image(image: Image.Image, target_size: int = 384) -> Image.Image:
    """
    Prepare *image* for BLIP captioning:
      1. Convert to RGB.
      2. Resize so the shorter side is *target_size* (BLIP's sweet spot).
      3. Apply a centre-weighted crop (85 % of each dimension) to discard
         busy borders and background regions that dominate the frame.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Resize so the shorter edge = target_size
    w, h = image.size
    scale = target_size / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    image = image.resize((new_w, new_h), Image.LANCZOS)

    # Centre crop — keep 85 % of each dimension to trim background borders
    crop_ratio = 0.85
    cw, ch = int(new_w * crop_ratio), int(new_h * crop_ratio)
    left   = (new_w - cw) // 2
    top    = (new_h - ch) // 2
    image  = image.crop((left, top, left + cw, top + ch))

    return image


# ── Caption utilities ─────────────────────────────────────────────────────────

def _clean_caption(caption: str) -> str:
    """Remove filler phrases and normalise whitespace."""
    text = caption.strip().lower()
    for phrase in _STOP_PHRASES:
        text = text.replace(phrase, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text[0].upper() + text[1:] if text else caption


def _strip_background_words(caption: str) -> str:
    """
    Remove colour/scene/surface words from *caption* so the search query
    focuses on product-specific terms.

    The original caption (shown to the user) is NOT modified — this function
    is only called when building the FAISS search query.
    """
    cleaned = _BG_WORD_RE.sub("", caption)
    # Collapse multiple spaces left behind
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    
    # Prune trailing hanging prepositions or articles (e.g. "on a", "with")
    hanging_re = re.compile(r"\b(on|in|with|next to|near|by|under|over|a|an|the|and|or|of)\b\s*$", re.IGNORECASE)
    while hanging_re.search(cleaned):
        cleaned = hanging_re.sub("", cleaned).strip()
        
    # Avoid returning an empty string
    return cleaned if cleaned else caption


def _is_electronics_related(caption: str) -> bool:
    """Return True if the caption mentions any electronics-domain keyword."""
    return bool(_ELECTRONICS_BOOST_RE.search(caption))


def _electronics_score(caption: str) -> int:
    """Count how many electronics keywords appear in *caption*."""
    return len(_ELECTRONICS_BOOST_RE.findall(caption))


# ── Core captioning (conditioned + unconditioned) ─────────────────────────────

def _run_blip(image: Image.Image, text_prefix: Optional[str] = None,
              max_new_tokens: int = 60) -> str:
    """
    Run BLIP on preprocessed *image*.

    Parameters
    ----------
    text_prefix : if provided, conditions generation (e.g. "a product:").
                  BLIP continues the sentence from this prefix — this steers
                  it toward describing what the product *is* rather than the
                  scene.
    """
    try:
        import torch

        device  = next(_model.parameters()).device

        if text_prefix:
            inputs = _processor(
                images=image,
                text=text_prefix,
                return_tensors="pt",
            ).to(device)
        else:
            inputs = _processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            output_ids = _model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=5,
                early_stopping=True,
            )

        return _processor.decode(output_ids[0], skip_special_tokens=True)

    except Exception as e:
        return f"[Caption error: {e}]"


# ── Public API ────────────────────────────────────────────────────────────────

def caption_image(image: Image.Image, max_new_tokens: int = 60) -> str:
    """
    Generate a natural-language caption for *image* using BLIP.

    Strategy (dual-pass):
      Pass 1 — Conditioned: "a product:" prefix → product-focused description.
      Pass 2 — Unconditioned: free generation   → scene description as fallback.
    Pick whichever caption contains more electronics keywords.  If neither
    mentions electronics, prefer the conditioned caption (it is less likely
    to describe the background).

    Parameters
    ----------
    image          : PIL.Image.Image  (any mode; converted internally)
    max_new_tokens : controls caption length

    Returns
    -------
    str — caption sentence, e.g. "Wireless over-ear headphones with noise cancellation"
    """
    _load_model()

    if _model_error:
        return f"[Image captioning unavailable: {_model_error}]"

    # ── Step 1: pre-process (resize + centre crop) ────────────────────────
    processed = _preprocess_image(image)

    # ── Step 2: dual-pass captioning ──────────────────────────────────────
    #   Conditioned pass: prime BLIP with a product-focused prefix
    PRODUCT_PREFIX = "a product photo of"
    cap_conditioned   = _run_blip(processed, text_prefix=PRODUCT_PREFIX,
                                  max_new_tokens=max_new_tokens)
    cap_unconditioned = _run_blip(processed, text_prefix=None,
                                  max_new_tokens=max_new_tokens)

    # Remove the prefix itself from the conditioned caption if BLIP echoed it
    for prefix in [PRODUCT_PREFIX, "a product photo of a", "a product of"]:
        if cap_conditioned.lower().startswith(prefix):
            cap_conditioned = cap_conditioned[len(prefix):].strip()

    cap_conditioned   = _clean_caption(cap_conditioned)
    cap_unconditioned = _clean_caption(cap_unconditioned)

    # ── Step 3: pick the better caption ──────────────────────────────────
    score_c = _electronics_score(cap_conditioned)
    score_u = _electronics_score(cap_unconditioned)

    if score_u > score_c:
        # Unconditioned captured more electronics terms — use it
        best_caption = cap_unconditioned
    else:
        # Conditioned (or tie) — use conditioned; it avoids background bias
        best_caption = cap_conditioned

    return best_caption if best_caption else cap_unconditioned


def image_to_search_query(image: Image.Image) -> tuple[str, str]:
    """
    Convert an image to a search query string suitable for FAISS retrieval.

    Returns
    -------
    (caption, search_query)
      caption      — human-readable description shown to the user
      search_query — background-filtered query fed to retrieve()
    """
    caption = caption_image(image)

    # If the caption starts with an error marker, use a generic fallback
    if caption.startswith("["):
        return caption, "electronics product"

    # Build search query: strip background/colour noise, boost with electronics
    # domain hint if no keywords are present.
    query_base = _strip_background_words(caption)

    if _is_electronics_related(query_base):
        search_query = query_base
    else:
        search_query = f"{query_base} electronics product"

    # Truncate to a reasonable length for the embedding model
    search_query = search_query[:300]

    return caption, search_query


def preload_model() -> None:
    """
    Call this at app startup (in a background thread) so the first image
    search doesn't have to wait for the model to download / load.
    """
    thread = threading.Thread(target=_load_model, daemon=True)
    thread.start()
