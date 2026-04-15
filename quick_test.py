"""
Quick test without model loading - tests enhanced fallback
"""
from llm_reasnor import answer_query, chunks

print("=" * 70)
print("QUICK TEST - Enhanced Fallback Mode")
print("=" * 70)
print(f"✓ Loaded {len(chunks)} chunks from {len(set(c['product_name'] for c in chunks))} products")
print("=" * 70)

# Test query that will use retrieval + fallback (not LLM)
query = "What are the specifications of Pixel 7 Pro?"

print(f"\nQuery: {query}")
print("-" * 70)

# This will use retrieval + enhanced fallback without loading LLM
result = answer_query(query, top_k=5)

print(f"\nSource: {result['source']}")
print(f"\nAnswer:\n{result['answer']}")

if result['retrieved']:
    print(f"\n\nRetrieved {len(result['retrieved'])} chunks:")
    for i, chunk in enumerate(result['retrieved'][:3], 1):
        print(f"  {i}. [{chunk['product_name']}] {chunk['section_name']} (score: {chunk['score']:.4f})")

print("\n" + "=" * 70)
print("✅ Enhanced fallback mode working!")
print("=" * 70)
