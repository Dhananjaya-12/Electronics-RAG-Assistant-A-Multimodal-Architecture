"""
Enhanced test script for the RAG system with improved prompts
"""
from llm_reasnor import answer_query, chunks, HF_TOKEN, HF_MODEL
import os

print("=" * 70)
print("ENHANCED RAG Product Catalog Query System - Test Script")
print("=" * 70)
print(f"Loaded {len(chunks)} chunks from {len(set(c['product_name'] for c in chunks))} products")
print(f"Using model: {HF_MODEL}")
print(f"HF Token configured: {'✓ Yes' if HF_TOKEN else '✗ NO - Please set HF_TOKEN in .env file!'}")
print("=" * 70)

# Test queries demonstrating different capabilities
test_queries = [
    "What products do you have?",  # Simple catalog query - local handler
    "What are the detailed specifications of the Pixel 8 Pro?",  # Detailed specs query
    "Compare the camera features of Pixel phones",  # Comparison query
    "Tell me about Nest Thermostat's smart features",  # Feature-focused query
]

print("\n🚀 Running test queries with enhanced RAG system...\n")

for i, query in enumerate(test_queries, 1):
    print(f"\n{'='*70}")
    print(f"Query {i}: {query}")
    print(f"{'='*70}")
    try:
        result = answer_query(query, top_k=7)  # Using increased top_k
        
        print(f"\n📊 Source: {result['source']}")
        print(f"\n💡 Answer:\n{result['answer']}")
        
        if result['retrieved']:
            print(f"\n📚 Retrieved {len(result['retrieved'])} relevant chunks:")
            for j, chunk in enumerate(result['retrieved'][:5], 1):
                print(f"   {j}. [{chunk['product_name']}] {chunk['section_name']} (score: {chunk['score']:.4f})")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    print(f"{'='*70}\n")

print("\n" + "=" * 70)
print("✅ Test complete! The enhanced RAG system is ready to use.")
print("=" * 70)
print("\n💡 Tips:")
print("  - Ask specific questions about product specifications")
print("  - Request comparisons between products")
print("  - Inquire about features, pricing, or availability")
print("  - The system will cite sources and offer follow-up assistance")
print("=" * 70)
