"""
diagnose_catalog.py
===================
Diagnostics: checks whether catalog has cross-product content bleed.

Inspects product_catalog.json and reports:
1. Products with content from OTHER products embedded in their sections
2. Empty sections
3. OCR validation results (font-metadata vs catalog keys)
"""

import json
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATALOG_PATH = os.path.join(BASE_DIR, "chunks", "product_catalog.json")
PDF_PATH     = os.path.join(BASE_DIR, "Data", "OUTPUT.pdf")

print("=" * 70)
print("🔬 RAG Catalog Diagnostics")
print("=" * 70)

# ── Load catalog ──────────────────────────────────────────────────────────────
with open(CATALOG_PATH, "r", encoding="utf-8") as f:
    catalog = json.load(f)

print(f"\n📦 Products in catalog: {len(catalog)}")
print(f"\n{'Product Name':<50} {'Sections':>8} {'Lines':>7}")
print("-" * 70)
for i, (prod, sections) in enumerate(catalog.items()):
    total_lines = sum(len(v) for v in sections.values() if isinstance(v, list))
    print(f"  {prod[:48]:<50} {len(sections):>8} {total_lines:>7}")

# ── Check for bleed: find cross-product references embedded in sections ───────
print("\n" + "=" * 70)
print("🔍 Cross-product content bleed check")
print("=" * 70)

# Collect all product names
all_names = list(catalog.keys())

bleed_count = 0
for prod, sections in catalog.items():
    for sec_name, lines in sections.items():
        if not isinstance(lines, list):
            continue
        for line in lines:
            # Check if line starts with "Product: <OtherProductName>"
            m = re.match(r"^Product\s*:\s*(.+)", line, re.IGNORECASE)
            if m:
                embedded = m.group(1).strip()
                if embedded.lower() != prod.lower():
                    print(f"  ⚠️  BLEED in [{prod}] → [{sec_name}]:")
                    print(f"       Embedded: 'Product: {embedded}'")
                    bleed_count += 1

if bleed_count == 0:
    print("  ✅ No cross-product content bleed detected!")
else:
    print(f"\n  ❌ {bleed_count} bleed instance(s) found — re-run chunks.py if persists")

# ── Empty sections check ──────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("🧹 Empty section check")
print("=" * 70)
empty_count = 0
for prod, sections in catalog.items():
    for sec_name, lines in sections.items():
        if not lines:
            empty_count += 1

print(f"  Empty sections: {empty_count}")
if empty_count == 0:
    print("  ✅ No empty sections found!")
else:
    print("  ⚠️  Some empty sections remain (harmless but can be cleaned)")

# ── OCR Validation ────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("🤖 OCR font-metadata cross-validation")
print("=" * 70)
try:
    from ocr_helpers import ocr_validate_catalog
    results = ocr_validate_catalog(catalog, PDF_PATH)
    print(f"  ✅ Verified by OCR:       {len(results['verified'])} products")
    print(f"  ⚠️  Not found by OCR:      {len(results['unverified'])} products")
    if results["unverified"]:
        for u in results["unverified"]:
            print(f"     - {u}")
    print(f"  💡 OCR-only (not in cat): {len(results['ocr_only'])} names")
    if results["ocr_only"][:5]:
        for o in results["ocr_only"][:5]:
            print(f"     - {o}")
except Exception as e:
    print(f"  ⚠️  OCR validation skipped: {e}")

print("\n" + "=" * 70)
print("✅ Diagnostics complete!")
print("=" * 70)
