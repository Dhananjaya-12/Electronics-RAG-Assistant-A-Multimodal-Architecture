"""
ocr_helpers.py
==============
OCR-style product-name extraction using PyMuPDF's per-character font metadata.

Since PyMuPDF exposes each text span's font size, flags (bold/italic), and
colour directly from the PDF rendering engine, we can visually locate product
headers WITHOUT needing an external OCR engine like Tesseract.

Strategy
--------
For each page we extract the "rawdict" representation, which gives us:
  page -> blocks -> lines -> spans -> characters
Each span carries:  font size, font flags (bold = bit 4 set), bbox.

A "product header" span is detected when:
  1. The span text starts with "Product:" (case-insensitive) OR
  2. The span is rendered in a noticeably larger / bolder font than the body
     baseline for that page AND the text looks like a product name.

This gives us an OCR-equivalent view of what a human would read as a product
label, without relying on the fragile text-flow order from `page.get_text()`.
"""

import re
import fitz  # PyMuPDF


# Min font-size ratio vs page baseline to be considered a header
_HEADER_SIZE_RATIO = 1.15
_PRODUCT_LABEL_RE  = re.compile(
    r"^(?:product\s*:?\s*|(?:google\s+)?(?:nest|pixel|fitbit|chromecast)\s+)",
    re.IGNORECASE
)


def _page_baseline_font_size(page) -> float:
    """Return the most common (modal) font size on the page as the baseline."""
    sizes: dict[float, int] = {}
    for block in page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]:
        if block.get("type") != 0:  # 0 = text block
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                sz = round(span.get("size", 0), 1)
                sizes[sz] = sizes.get(sz, 0) + 1
    return max(sizes, key=sizes.get, default=10.0)


def extract_product_names_from_page(page) -> list[str]:
    """
    Return all product names visually identified on this page.

    Detection rules (applied in priority order):
      A) Span text matches r"^Product\s*:" → extract text after the colon.
      B) Span is bold (flag bit 4) OR oversized (>= baseline * ratio) AND
         the content looks like a product-name token.

    Returns a list of product name strings (may be empty).
    """
    baseline = _page_baseline_font_size(page)
    found: list[str] = []

    raw = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            # Reconstruct the full line text from spans
            line_text = "".join(s.get("text", "") for s in line.get("spans", []))
            line_text = line_text.strip()
            if not line_text:
                continue

            # Rule A: explicit "Product: Name" label
            m = re.match(r"^Product\s*:\s*(.+)", line_text, re.IGNORECASE)
            if m:
                name = m.group(1).strip().rstrip(".")
                if name:
                    found.append(name)
                continue

            # Rule B: bold or oversized text that looks like a product name
            for span in line.get("spans", []):
                sz    = span.get("size", 0)
                flags = span.get("flags", 0)
                is_bold    = bool(flags & 2**4)   # bit 4 = bold
                is_big     = sz >= baseline * _HEADER_SIZE_RATIO
                if (is_bold or is_big):
                    txt = span.get("text", "").strip()
                    # Must look like a named product (contains letters, not just
                    # punctuation / prices / short codes)
                    if len(txt) >= 5 and _PRODUCT_LABEL_RE.search(txt):
                        name = re.sub(r"^Product\s*:\s*", "", txt, flags=re.IGNORECASE).strip()
                        if name and name not in found:
                            found.append(name)
                    break  # only inspect the first content-bearing span per line

    return found


def build_page_product_map(pdf_path: str) -> dict[int, list[str]]:
    """
    Returns {page_number: [product_name, ...]} for the entire PDF.
    Page numbers are 0-indexed.
    """
    doc = fitz.open(pdf_path)
    page_map: dict[int, list[str]] = {}
    for page_num in range(len(doc)):
        page = doc[page_num]
        names = extract_product_names_from_page(page)
        if names:
            page_map[page_num] = names
    doc.close()
    return page_map


def ocr_validate_catalog(catalog: dict, pdf_path: str) -> dict:
    """
    Cross-validate an already-parsed catalog against OCR-detected product names.

    For any catalog key that does NOT appear anywhere in the OCR-found names,
    flag it as potentially misidentified.

    Returns:
      {
        "verified":     [list of catalog keys confirmed by OCR],
        "unverified":   [list of catalog keys NOT found by OCR],
        "ocr_only":     [OCR names not in catalog — possible missing products],
      }
    """
    page_map   = build_page_product_map(pdf_path)
    all_ocr    = {name.lower() for names in page_map.values() for name in names}
    catalog_lc = {k.lower(): k for k in catalog}

    verified   = [v for k, v in catalog_lc.items() if k in all_ocr]
    unverified = [v for k, v in catalog_lc.items() if k not in all_ocr]
    ocr_only   = [n for n in all_ocr if n not in catalog_lc]

    return {
        "verified":   sorted(verified),
        "unverified": sorted(unverified),
        "ocr_only":   sorted(ocr_only),
    }
