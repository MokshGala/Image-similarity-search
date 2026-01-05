"""
Extract Embeddings for All Images

Purpose:
- Load trained embedding model
- Generate embeddings for ALL images (not just training set)
- Save to disk for FAISS indexing
- This runs ONCE after training

Why precompute?
- Embedding extraction takes ~20ms per image
- 88K images = 30 minutes of computation
- In production, we only embed the query image (fast)
- All database images are precomputed (instant lookup)
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.model import MODEL_SAVE_PATH, STYLES_CSV, IMAGES_DIR, EMBEDDINGS_PATH, IMAGE_IDS_PATH


def load_and_preprocess_image(img_path, img_size=(224, 224)):
    """
    Load and preprocess a single image.
    
    Returns:
        Preprocessed numpy array (1, 224, 224, 3) or None if fails
    """
    try:
        img = Image.open(img_path).convert('RGB')
        img = img.resize(img_size)
        img_array = img_to_array(img)
        img_array = preprocess_input(img_array)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array
    except Exception as e:
        return None


def extract_embeddings_batch(model, image_paths, batch_size=64):
    """
    Extract embeddings in batches for efficiency.
    
    Args:
        model: Trained embedding model
        image_paths: List of image file paths
        batch_size: Process this many images at once
    
    Returns:
        numpy array of embeddings (N, embedding_dim)
    """
    embeddings = []
    
    for i in tqdm(range(0, len(image_paths), batch_size), desc="Extracting embeddings"):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = []
        
        for img_path in batch_paths:
            img = load_and_preprocess_image(img_path)
            if img is not None:
                batch_images.append(img[0])  # Remove batch dim
        
        if len(batch_images) > 0:
            batch_images = np.array(batch_images)
            batch_embeddings = model.predict(batch_images, verbose=0)
            embeddings.append(batch_embeddings)
    
    return np.vstack(embeddings)


def main():
    """
    Main extraction pipeline.
    
    Steps:
    1. Load trained model
    2. Get all valid image IDs
    3. Extract embeddings in batches
    4. Save embeddings and IDs
    """
    
    print("="*60)
    print("EMBEDDING EXTRACTION")
    print("="*60)
    
    # Check if model exists
    inference_model_path = MODEL_SAVE_PATH.replace('.h5', '_inference.h5')
    
    if not os.path.exists(inference_model_path):
        print(f"✗ Model not found: {inference_model_path}")
        print("  Run backend/model/train.py first!")
        return
    
    # Step 1: Load model
    print("\n[1/4] Loading trained embedding model...")
    model = tf.keras.models.load_model(inference_model_path, compile=False)
    print(f"✓ Model loaded: {model.output_shape}")
    
    # Step 2: Prepare image list
    print("\n[2/4] Scanning images directory...")
    
    # Get all valid images from CSV
    df = pd.read_csv(STYLES_CSV, on_bad_lines='skip')
    print(f"✓ Total images in CSV: {len(df)}")
    
    # Filter to existing images
    valid_ids = []
    valid_paths = []
    
    for img_id in tqdm(df['id'].values, desc="Validating images"):
        img_path = os.path.join(IMAGES_DIR, f"{img_id}.jpg")
        if os.path.exists(img_path):
            valid_ids.append(img_id)
            valid_paths.append(img_path)
    
    print(f"✓ Valid images found: {len(valid_ids)}")
    
    # Step 3: Extract embeddings
    print("\n[3/4] Extracting embeddings...")
    print(f"  Batch size: 64")
    print(f"  Total batches: {len(valid_ids) // 64 + 1}")
    print()
    
    embeddings = extract_embeddings_batch(
        model=model,
        image_paths=valid_paths,
        batch_size=64
    )
    
    print(f"\n✓ Embeddings shape: {embeddings.shape}")
    print(f"✓ Memory usage: {embeddings.nbytes / (1024**2):.2f} MB")
    
    # Step 4: Save to disk
    print("\n[4/4] Saving embeddings...")
    
    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    
    np.save(EMBEDDINGS_PATH, embeddings)
    np.save(IMAGE_IDS_PATH, np.array(valid_ids))
    
    print(f"✓ Embeddings saved: {EMBEDDINGS_PATH}")
    print(f"✓ Image IDs saved: {IMAGE_IDS_PATH}")
    
    # Verification
    print("\n" + "="*60)
    print("EXTRACTION COMPLETE")
    print("="*60)
    print(f"Total embeddings: {len(embeddings)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"File sizes:")
    print(f"  - embeddings.npy: {os.path.getsize(EMBEDDINGS_PATH) / (1024**2):.2f} MB")
    print(f"  - image_ids.npy: {os.path.getsize(IMAGE_IDS_PATH) / (1024**2):.2f} MB")
    print()
    print("✓ Ready for FAISS indexing!")
    print("  Next step: Run scripts/build_faiss.py")


if __name__ == "__main__":
    main()