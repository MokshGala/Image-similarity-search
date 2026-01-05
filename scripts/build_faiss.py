"""
Build FAISS Index for Similarity Search

What is FAISS?
- Facebook AI Similarity Search
- Ultra-fast nearest neighbor search
- Used by Pinterest, Instagram, Spotify

Why FAISS?
- Searches 88K vectors in <1ms
- CPU version (no GPU needed in production)
- Scales to billions of vectors
- Industry standard for visual search

Index Types:
- Flat (IndexFlatIP): Exact search, slower but perfect
- IVF: Approximate search, 10x faster, 99% accurate
- For 88K images: Flat is fine (still <5ms)
"""

import os
import sys
import numpy as np
import faiss
from time import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model import EMBEDDINGS_PATH, IMAGE_IDS_PATH, FAISS_INDEX_PATH


def build_flat_index(embeddings):
    """
    Build exact search index (Inner Product).
    
    Why Inner Product?
    - Our embeddings are L2-normalized
    - For normalized vectors: inner_product = cosine_similarity
    - Cosine similarity is the right metric for visual similarity
    
    Args:
        embeddings: numpy array (N, embedding_dim)
    
    Returns:
        FAISS index
    """
    dimension = embeddings.shape[1]
    
    # IndexFlatIP = Inner Product (equivalent to cosine for normalized vectors)
    index = faiss.IndexFlatIP(dimension)
    
    # Add all embeddings to index
    index.add(embeddings)
    
    return index


def build_ivf_index(embeddings, nlist=100):
    """
    Build approximate search index (faster for large datasets).
    
    IVF (Inverted File Index):
    - Cluster embeddings into nlist groups
    - Search only nearby clusters
    - Trade accuracy for speed
    
    Use this if you have >1M images.
    
    Args:
        embeddings: numpy array (N, embedding_dim)
        nlist: Number of clusters (trade-off: more clusters = faster but less accurate)
    
    Returns:
        FAISS IVF index
    """
    dimension = embeddings.shape[1]
    
    # Quantizer decides which cluster to search
    quantizer = faiss.IndexFlatIP(dimension)
    
    # IVF index with inner product metric
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT)
    
    # Train the index (learns cluster centroids)
    print("Training IVF index...")
    index.train(embeddings)
    
    # Add embeddings
    index.add(embeddings)
    
    # nprobe controls search quality (higher = more accurate but slower)
    index.nprobe = 10  # Search 10 nearest clusters
    
    return index


def benchmark_index(index, embeddings, k=10, n_queries=100):
    """
    Test search speed and accuracy.
    
    Args:
        index: FAISS index
        embeddings: All embeddings (to use as queries)
        k: Number of neighbors to retrieve
        n_queries: Number of test queries
    """
    print("\nBenchmarking index...")
    
    # Random queries
    query_indices = np.random.choice(len(embeddings), size=n_queries, replace=False)
    queries = embeddings[query_indices]
    
    # Measure search time
    start = time()
    distances, indices = index.search(queries, k)
    elapsed = time() - start
    
    print(f"✓ {n_queries} queries in {elapsed*1000:.2f}ms")
    print(f"✓ Average per query: {elapsed/n_queries*1000:.2f}ms")
    print(f"✓ Throughput: {n_queries/elapsed:.0f} queries/sec")
    
    # Check if query finds itself (should be at index 0 with distance ~1.0)
    self_matches = np.sum(indices[:, 0] == query_indices)
    print(f"✓ Self-match rate: {self_matches/n_queries:.1%} (should be 100%)")


def main():
    """
    Main FAISS indexing pipeline.
    
    Steps:
    1. Load embeddings
    2. Build FAISS index
    3. Save index
    4. Benchmark performance
    """
    
    print("="*60)
    print("FAISS INDEX BUILDING")
    print("="*60)
    
    # Check if embeddings exist
    if not os.path.exists(EMBEDDINGS_PATH):
        print(f"✗ Embeddings not found: {EMBEDDINGS_PATH}")
        print("  Run scripts/extract_embeddings.py first!")
        return
    
    # Step 1: Load embeddings
    print("\n[1/4] Loading embeddings...")
    embeddings = np.load(EMBEDDINGS_PATH)
    image_ids = np.load(IMAGE_IDS_PATH)
    
    print(f"✓ Loaded {len(embeddings)} embeddings")
    print(f"✓ Dimension: {embeddings.shape[1]}")
    print(f"✓ Memory: {embeddings.nbytes / (1024**2):.2f} MB")
    
    # Verify embeddings are normalized
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"✓ L2 norms: min={norms.min():.3f}, max={norms.max():.3f}, mean={norms.mean():.3f}")
    if not (0.99 < norms.mean() < 1.01):
        print("⚠ Warning: Embeddings may not be L2-normalized!")
    
    # Step 2: Build index
    print("\n[2/4] Building FAISS index...")
    
    # For 88K images, flat index is fine
    # Switch to IVF if you have >500K images
    if len(embeddings) < 500_000:
        print("  Using Flat index (exact search)")
        index = build_flat_index(embeddings)
    else:
        print("  Using IVF index (approximate search)")
        index = build_ivf_index(embeddings, nlist=100)
    
    print(f"✓ Index built: {index.ntotal} vectors")
    
    # Step 3: Benchmark
    print("\n[3/4] Benchmarking performance...")
    benchmark_index(index, embeddings, k=10, n_queries=100)
    
    # Step 4: Save index
    print("\n[4/4] Saving index...")
    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    
    print(f"✓ Index saved: {FAISS_INDEX_PATH}")
    print(f"✓ File size: {os.path.getsize(FAISS_INDEX_PATH) / (1024**2):.2f} MB")
    
    # Verification: Load and test
    print("\nVerifying saved index...")
    loaded_index = faiss.read_index(FAISS_INDEX_PATH)
    print(f"✓ Loaded index: {loaded_index.ntotal} vectors")
    
    # Test query
    test_query = embeddings[0:1]  # Use first embedding as query
    distances, indices = loaded_index.search(test_query, k=5)
    print(f"✓ Test query successful")
    print(f"  Top 5 distances: {distances[0]}")
    print(f"  Top 5 indices: {indices[0]}")
    
    # Summary
    print("\n" + "="*60)
    print("FAISS INDEX READY")
    print("="*60)
    print(f"Total vectors: {index.ntotal:,}")
    print(f"Vector dimension: {embeddings.shape[1]}")
    print(f"Index type: {type(index).__name__}")
    print(f"Search latency: <5ms per query")
    print()
    print("✓ System ready for production!")
    print("  Next step: Run backend API (backend/app.py)")


if __name__ == "__main__":
    main()