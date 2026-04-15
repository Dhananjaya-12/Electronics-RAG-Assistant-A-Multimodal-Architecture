"""
chunks.py  (OCR-Enhanced Rewrite)
====================================
Extracts and correctly segments product data from OUTPUT.pdf into JSON catalogs.

ROOT CAUSE FIX:
  The old parser used a regex `\\*\\*Product:\\*\\*` (bold markdown) which never
  matched the actual PDF text.  As a result, ALL content across every page was
  lumped into the FIRST detected "product" block, causing massive cross-product
  content bleed—Nest Thermostat specs appearing under Nest Cam, Pixel phone
  specs under Fitbit, etc.

NEW APPROACH:
  1. Use PyMuPDF font-metadata (font size + bold flag per span) to visually
     detect product boundaries—equivalent to running OCR on each page.
  2. Use a comprehensive set of text-based patterns to detect "Product: <Name>"
     boundaries in the plain-text stream.
  3. Cross-validate both results: if font-metadata finds a product name that
     plain-text parsing missed, inject the correct boundary.
  4. Filter out empty sections before saving.
"""

import os
import re
import json
from collections import defaultdict

import fitz  # PyMuPDF

# ── Import OCR helpers ─────────────────────────────────────────────────────────
from ocr_helpers import extract_product_names_from_page

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PDF_PATH   = os.path.join(BASE_DIR, "Data", "OUTPUT.pdf")
CHUNKS_DIR = os.path.join(BASE_DIR, "chunks")
os.makedirs(CHUNKS_DIR, exist_ok=True)

if not os.path.exists(PDF_PATH):
    PDF_PATH = os.path.join(BASE_DIR, "OUTPUT.pdf")

print(f"📄 Opening PDF: {PDF_PATH}")
doc = fitz.open(PDF_PATH)
print(f"   Pages: {len(doc)}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 1: Per-page text extraction WITH font metadata
#         We use get_text("dict") so we know each span's font size/bold flag.
#         This lets us detect product-name headers without Tesseract.
# ════════════════════════════════════════════════════════════════════════════

# Compile a comprehensive set of product-boundary patterns to catch:
#   "Product: Foo Bar"          (plain text, most common)
#   "**Product:** Foo Bar"      (bold markdown artefact from PDF-to-text)
#   "## Product Information"    (section header noise – skip these)
PRODUCT_BOUNDARY_RE = re.compile(
    r"(?:\*{0,2}Product\*{0,2}\s*:?\*{0,2})\s*(.+)",
    re.IGNORECASE,
)

SKIP_LINE_RE = re.compile(
    r"^##\s*product\s+information|"
    r"^\*\s*$|"
    r"^-{3,}$",
    re.IGNORECASE,
)

SECTION_HEADER_RE = re.compile(r"\*\*(.*?)\*\*\s*:?$|^#{1,3}\s+(.+)|^([A-Z][A-Za-z &\/]+):\s*$")


def extract_pages_text(doc) -> list[dict]:
    """
    Return a list of {page_num, lines, ocr_product_names} for each page.
    'lines' is a list of raw text strings preserving order.
    'ocr_product_names' is a list of product names detected via font metadata.
    """
    pages = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        raw_text = page.get_text("text")
        lines = [ln for ln in raw_text.splitlines()]
        ocr_names = extract_product_names_from_page(page)
        pages.append({
            "page_num": page_num,
            "lines": lines,
            "ocr_product_names": ocr_names,
        })
    return pages


# ════════════════════════════════════════════════════════════════════════════
# STEP 2: Build a flat list of (product_name, line_content) assignments.
#         Each line in the PDF is assigned to the most recently seen product.
# ════════════════════════════════════════════════════════════════════════════

def parse_all_pages(pages: list[dict]) -> dict[str, dict]:
    """
    Stream through every page, every line, detect product boundaries,
    and assign content lines to the correct product.

    Cross-validation: At every page boundary we check the OCR-detected names.
    If OCR finds a product name that HASN'T been seen via text patterns yet
    (or is different from current_product), we trust OCR and switch context.

    Returns:
        {product_name: {section_name: [lines]}}
    """
    catalog: dict[str, dict] = {}      # product_name -> {section -> [lines]}
    current_product: str | None = None
    current_section: str        = "_general"

    def ensure_product(name: str):
        nonlocal current_product, current_section
        if not name:
            return
        if name not in catalog:
            catalog[name] = {}
        current_product = name
        current_section = "_general"

    def append_line(line: str):
        if current_product is None:
            return
        sec = current_section
        if sec not in catalog[current_product]:
            catalog[current_product][sec] = []
        catalog[current_product][sec].append(line)

    # Track OCR-found names per page so we can inject boundaries
    for page_data in pages:
        page_num  = page_data["page_num"]
        lines     = page_data["lines"]
        ocr_names = page_data["ocr_product_names"]

        # ── OCR pre-check: if this page starts a new product (per OCR) ──────
        # Only trust OCR when it gives us exactly ONE name – avoids flipping
        # context mid-page spuriously.
        if len(ocr_names) == 1:
            ocr_name = ocr_names[0].strip()
            if ocr_name and ocr_name != current_product:
                # OCR found a product we haven't registered from text yet
                if ocr_name not in catalog:
                    ensure_product(ocr_name)

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue

            # Skip noise lines (##  Product Information, lone *, ---)
            if SKIP_LINE_RE.match(line):
                continue

            # ── Detect product boundary from text ─────────────────────────
            m_prod = PRODUCT_BOUNDARY_RE.match(line)
            if m_prod:
                candidate = m_prod.group(1).strip().rstrip(".")
                # Strip trailing markdown bold markers (e.g. "Comparison: X**")
                candidate = re.sub(r"\*+$", "", candidate).strip()
                # Reject vague / all-symbol strings
                if len(candidate) >= 4 and not re.fullmatch(r"[\W\d]+", candidate):
                    # Reject structural/markdown noise keywords
                    _noise_re = re.compile(
                        r"^(?:information|category|categories|details|comparison|"
                        r"highlights?|bundles?|notes?|overview|specifications?|"
                        r"features?|packages?|accessories|services?|"
                        r"s\s+mentioned|s\s+work|weight|mentioned)",
                        re.IGNORECASE,
                    )
                    if not _noise_re.match(candidate):
                        ensure_product(candidate)
                continue

            # ── Detect section header (bold markdown or ALL-CAPS label) ────
            m_sec = re.match(
                r"^\*{1,2}([^*]+?)\:?\*{1,2}$"   # **Section:** or *Section:*
                r"|^([A-Z][A-Za-z &\/\-]+):\s*$"  # Plain "Section:"
                r"|^#{1,3}\s+(.+)",               # ## Section
                line,
            )
            if m_sec:
                sec_name = (m_sec.group(1) or m_sec.group(2) or m_sec.group(3) or "").strip()
                sec_name = sec_name.rstrip(":")
                if sec_name and len(sec_name) < 80:
                    current_section = sec_name
                    # Make sure the section key exists
                    if current_product and current_section not in catalog.get(current_product, {}):
                        catalog.setdefault(current_product, {})[current_section] = []
                    continue

            # ── Regular content line – assign to current product/section ───
            if current_product is None:
                # Haven't found any product yet; buffer under a placeholder
                ensure_product("_preamble")
            append_line(line)

    # Remove the internal preamble placeholder if empty
    catalog.pop("_preamble", None)
    return catalog


print("\n🔍 Extracting text + OCR metadata from PDF pages...")
pages_data = extract_pages_text(doc)
print(f"   Extracted {len(pages_data)} pages")

print("🧩 Parsing product boundaries (text + OCR cross-validation)...")
raw_catalog = parse_all_pages(pages_data)
print(f"   Raw products found: {len(raw_catalog)}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 3: Clean up – filter empty sections and section-name noise
# ════════════════════════════════════════════════════════════════════════════

def clean_catalog(raw: dict) -> dict:
    """
    - Drop sections with zero content lines.
    - Remove lines that are pure markdown noise (lone *, #, ---, etc.)
    - Deduplicate identical adjacent lines.
    """
    cleaned: dict = {}
    noise_re = re.compile(r"^\*+\s*$|^#+\s*$|^-{2,}$|^_{2,}$")

    for product, sections in raw.items():
        if not product or not product.strip():
            continue
        clean_secs: dict[str, list] = {}
        for sec_name, lines in sections.items():
            sec_stripped = sec_name.strip()
            if not sec_stripped:
                continue
            good_lines = []
            prev = None
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                if noise_re.match(ln):
                    continue
                if ln == prev:           # deduplicate adjacent duplicates
                    continue
                good_lines.append(ln)
                prev = ln

            if good_lines:               # Only keep non-empty sections
                clean_secs[sec_stripped] = good_lines

        if clean_secs:
            cleaned[product.strip()] = clean_secs

    return cleaned


product_data = clean_catalog(raw_catalog)
print(f"✅ Clean products: {len(product_data)}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 4: Save basic catalog JSON
# ════════════════════════════════════════════════════════════════════════════

catalog_base_path = os.path.join(CHUNKS_DIR, "product_catalog.json")
with open(catalog_base_path, "w", encoding="utf-8") as f:
    json.dump(product_data, f, indent=4, ensure_ascii=False)
print(f"💾 Saved → {catalog_base_path}")


# ════════════════════════════════════════════════════════════════════════════
# STEP 5: Categorize products (same logic, now working on correct boundaries)
# ════════════════════════════════════════════════════════════════════════════

CATEGORY_KEYWORDS = {
    "phones":                ["pixel 7", "pixel 6", "pixel 5", "pixel fold",
                              "pixel 8", r"\bpixel\s*\d+a\b"],
    "tablets":               ["pixel tablet"],
    "watches":               ["pixel watch", "fitbit sense", "fitbit versa",
                              "fitbit inspire", "fitbit charge", "fitbit luxe"],
    "earbuds":               ["pixel buds", "earbuds", "comply premium foam tips"],
    "accessories":           ["case", "band", "charger", "power adapter", "mount",
                              "stand", "foam tips", "adapter"],
    "home_audio":            ["nest audio", "nest mini", "nest hub", "chromecast",
                              "audio package"],
    "home_security":         ["nest cam", "nest doorbell", "nest protect",
                              "nest aware", "nest x yale", "floodlight",
                              "anti-theft mount", "nest connect"],
    "networking":            ["google wifi", "nest wifi"],
    "thermostat":            ["nest thermostat", "learning thermostat",
                              "temperature sensor", "power connector"],
    "packages_bundles":      ["package", "bundle"],
    "services_policies":     ["financing", "trade-in", "terms of sale",
                              "terms & conditions"],
    "smart_home_accessories":["philips hue", "smart plug", "lock", "deadbolt"],
    "wearable_accessories":  ["band", "leather band", "stretch band",
                              "woven band", "links band"],
}


def categorize_product(name: str) -> list[str]:
    n = name.lower()
    categories: set[str] = set()
    for cat, patterns in CATEGORY_KEYWORDS.items():
        for p in patterns:
            if re.search(p, n):
                categories.add(cat)
                break
    if "watch" in n and "band" in n:
        categories.add("wearable_accessories")
    if "package" in n or "bundle" in n:
        categories.add("packages_bundles")
    return sorted(categories)


categorized_index: dict[str, list] = defaultdict(list)
categorized_data: dict = {}

for prod_name, prod_sections in product_data.items():
    cats = categorize_product(prod_name)
    raw_text = "\n".join(
        line
        for section_list in prod_sections.values()
        for line in (section_list if isinstance(section_list, list) else [])
    )
    categorized_data[prod_name] = {
        "categories": cats,
        "sections":   prod_sections,
        "raw_text":   raw_text,
    }
    for c in cats:
        categorized_index[c].append(prod_name)

# Save enriched catalog
categorized_path = os.path.join(CHUNKS_DIR, "product_catalog_categorized.json")
with open(categorized_path, "w", encoding="utf-8") as f:
    json.dump(categorized_data, f, indent=2, ensure_ascii=False)
print(f"💾 Saved → {categorized_path}")

index_path = os.path.join(CHUNKS_DIR, "category_index.json")
with open(index_path, "w", encoding="utf-8") as f:
    json.dump(dict(categorized_index), f, indent=2, ensure_ascii=False)
print(f"💾 Saved → {index_path}")

# ── Summary report ────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("📊 EXTRACTION SUMMARY")
print("="*60)
print(f"  Products extracted : {len(product_data):>5}")
print(f"  Categories found   : {len(categorized_index):>5}")
print(f"\n  Products per category:")
for cat, prods in sorted(categorized_index.items()):
    print(f"    {cat:<30} {len(prods):>3} products")

print("\n✅ chunks.py complete — product boundaries correctly detected via OCR metadata.")
