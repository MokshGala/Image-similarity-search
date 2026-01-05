"""
FastAPI Backend for Image Similarity Search

Production Architecture:
1. Load model + FAISS index ONCE at startup (not per request)
2. Accept image upload
3. Extract embedding (20ms)
4. FAISS search (1ms)
5. Return similar image IDs

Why FastAPI?
- Modern async Python framework
- Auto-generated API docs
- Fast (rivals Node.js/Go)
- Type hints + validation
"""

import os
import io
import numpy as np
import faiss
import tensorflow as tf
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from keras.preprocessing.image import img_to_array
from keras.applications.resnet50 import preprocess_input
from pydantic import BaseModel
from typing import List

from model import (
    MODEL_SAVE_PATH, FAISS_INDEX_PATH, 
    IMAGE_IDS_PATH, TOP_K
)


# ============================================================================
# STARTUP: LOAD MODEL AND INDEX (ONCE)
# ============================================================================

print("="*60)
print("LOADING MODEL AND INDEX...")
print("="*60)

# Load embedding model
inference_model_path = MODEL_SAVE_PATH.replace('.h5', '_inference.h5')
if not os.path.exists(inference_model_path):
    raise FileNotFoundError(f"Model not found: {inference_model_path}")

embedding_model = tf.keras.models.load_model(inference_model_path, compile=False)
print(f"✓ Model loaded: {embedding_model.output_shape}")

# Load FAISS index
if not os.path.exists(FAISS_INDEX_PATH):
    raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")

faiss_index = faiss.read_index(FAISS_INDEX_PATH)
print(f"✓ FAISS index loaded: {faiss_index.ntotal:,} vectors")

# Load image IDs
if not os.path.exists(IMAGE_IDS_PATH):
    raise FileNotFoundError(f"Image IDs not found: {IMAGE_IDS_PATH}")

image_ids = np.load(IMAGE_IDS_PATH)
print(f"✓ Image IDs loaded: {len(image_ids):,} images")

print("✓ System ready for inference!")
print("="*60 + "\n")


# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(
    title="Image Similarity Search API",
    description="Upload an image and get visually similar images",
    version="1.0.0"
)

# Enable CORS (for React frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# DATA MODELS
# ============================================================================

class SimilarImage(BaseModel):
    """Response model for similar image."""
    image_id: int
    similarity: float  # Cosine similarity score (0-1)


class SearchResponse(BaseModel):
    """Response model for search endpoint."""
    query_processed: bool
    similar_images: List[SimilarImage]
    search_time_ms: float


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def preprocess_uploaded_image(image_bytes: bytes) -> np.ndarray:
    """
    Preprocess uploaded image for embedding extraction.
    
    Args:
        image_bytes: Raw image bytes from upload
    
    Returns:
        Preprocessed numpy array (1, 224, 224, 3)
    """
    try:
        # Load image from bytes
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Resize to model input size
        img = img.resize((224, 224))
        
        # Convert to array and preprocess
        img_array = img_to_array(img)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")


def extract_embedding(image_array: np.ndarray) -> np.ndarray:
    """
    Extract embedding vector from preprocessed image.
    
    Args:
        image_array: Preprocessed image (1, 224, 224, 3)
    
    Returns:
        Embedding vector (1, 128)
    """
    embedding = embedding_model.predict(image_array, verbose=0)
    return embedding


def search_similar_images(query_embedding: np.ndarray, k: int = TOP_K) -> tuple:
    """
    Search for similar images using FAISS.
    
    Args:
        query_embedding: Query embedding vector (1, 128)
        k: Number of similar images to return
    
    Returns:
        Tuple of (distances, indices)
    """
    # FAISS search (returns cosine similarity for normalized vectors)
    distances, indices = faiss_index.search(query_embedding, k)
    
    return distances[0], indices[0]


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "online",
        "model": "Triplet Network (ResNet50)",
        "index_size": faiss_index.ntotal,
        "embedding_dim": 128
    }


@app.get("/health")
async def health_check():
    """Detailed health check."""
    return {
        "status": "healthy",
        "model_loaded": embedding_model is not None,
        "faiss_loaded": faiss_index is not None,
        "total_images": len(image_ids),
        "ready": True
    }


@app.post("/search", response_model=SearchResponse)
async def search_similar(file: UploadFile = File(...)):
    """
    Upload an image and get similar images.
    
    Args:
        file: Uploaded image file (jpg, png)
    
    Returns:
        List of similar images with similarity scores
    """
    import time
    start_time = time.time()
    
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Preprocess
        image_array = preprocess_uploaded_image(image_bytes)
        
        # Extract embedding
        query_embedding = extract_embedding(image_array)
        
        # Search
        distances, indices = search_similar_images(query_embedding, k=TOP_K)
        
        # Build response
        similar_images = []
        for dist, idx in zip(distances, indices):
            similar_images.append(
                SimilarImage(
                    image_id=int(image_ids[idx]),
                    similarity=float(dist)  # Cosine similarity (higher = more similar)
                )
            )
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return SearchResponse(
            query_processed=True,
            similar_images=similar_images,
            search_time_ms=round(elapsed_ms, 2)
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.get("/image/{image_id}")
async def get_image_info(image_id: int):
    """
    Get information about an image by ID.
    
    Args:
        image_id: Image ID from dataset
    
    Returns:
        Image metadata
    """
    # Check if image exists
    if image_id not in image_ids:
        raise HTTPException(status_code=404, detail="Image not found")
    
    return {
        "image_id": image_id,
        "image_url": f"/images/{image_id}.jpg",
        "in_index": True
    }


# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("STARTING API SERVER")
    print("="*60)
    print("Server: http://localhost:8000")
    print("Docs: http://localhost:8000/docs")
    print("="*60 + "\n")
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False  # Set to True for development
    )