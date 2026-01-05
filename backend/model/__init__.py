"""
Model configuration and constants.
"""

# Image preprocessing (must match ResNet50 requirements)
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_CHANNELS = 3
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Embedding configuration
EMBEDDING_DIM = 128  # Sweet spot: compact but expressive

# Training configuration
BATCH_SIZE = 32      # Fits in most GPUs/CPUs
EPOCHS = 3           # Metric learning converges fast
LEARNING_RATE = 1e-4 # Conservative for fine-tuning

# Dataset sampling
TRAIN_SAMPLE_SIZE = 10_000  # As per requirements

# Paths
MODEL_SAVE_PATH = "backend/model/saved_model/embedding_model.h5"
STYLES_CSV = "backend/data/styles.csv"
IMAGES_DIR = "images"

# FAISS configuration
FAISS_INDEX_PATH = "backend/faiss_index/index.faiss"
EMBEDDINGS_PATH = "backend/embeddings/embeddings.npy"
IMAGE_IDS_PATH = "backend/embeddings/image_ids.npy"
TOP_K = 10  # Number of similar images to return