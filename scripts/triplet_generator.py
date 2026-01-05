"""
Efficient Triplet Data Generator

Strategy:
1. Group images by articleType (e.g., "Tshirts", "Jeans", "Watches")
2. For each anchor:
   - Positive: random image from SAME articleType
   - Negative: random image from DIFFERENT articleType
3. Load images on-the-fly (avoid loading 10K images into RAM)

Why this works:
- articleType is a strong similarity signal (T-shirts look similar)
- Online triplet mining (generate triplets during training)
- Memory efficient (load only batch_size * 3 images at a time)
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input
import tensorflow as tf


class TripletGenerator(tf.keras.utils.Sequence):
    """
    Custom data generator for triplet training.
    
    Benefits over loading all data:
    - RAM efficient: loads only current batch
    - Fast iteration: no upfront loading time
    - Augmentation-ready: can add transforms easily
    """
    
    def __init__(
        self,
        image_ids,
        metadata_df,
        images_dir,
        batch_size=32,
        img_size=(224, 224),
        shuffle=True
    ):
        """
        Args:
            image_ids: List of image IDs to use (sampled subset)
            metadata_df: DataFrame with 'id' and 'articleType' columns
            images_dir: Path to images folder
            batch_size: Number of triplets per batch
            img_size: Target image size (height, width)
            shuffle: Whether to shuffle after each epoch
        """
        self.image_ids = image_ids
        self.metadata_df = metadata_df
        self.images_dir = images_dir
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        
        # Build lookup structures
        self._build_index()
        
        # Shuffle initial order
        if self.shuffle:
            np.random.shuffle(self.image_ids)
    
    def _build_index(self):
        """
        Create fast lookup: articleType -> list of image IDs
        
        This enables O(1) sampling of positive/negative pairs
        """
        # Filter metadata to only include our sampled images
        self.metadata = self.metadata_df[
            self.metadata_df['id'].isin(self.image_ids)
        ].copy()
        
        # Group images by article type
        self.type_to_images = {}
        for article_type in self.metadata['articleType'].unique():
            img_ids = self.metadata[
                self.metadata['articleType'] == article_type
            ]['id'].values
            
            # Only use types with at least 2 images (for positive pairs)
            if len(img_ids) >= 2:
                self.type_to_images[article_type] = img_ids
        
        self.article_types = list(self.type_to_images.keys())
        
        print(f"✓ Indexed {len(self.article_types)} article types")
        print(f"✓ Top types: {self.article_types[:5]}")
    
    def __len__(self):
        """Number of batches per epoch."""
        return len(self.image_ids) // self.batch_size
    
    def __getitem__(self, idx):
        """
        Generate one batch of triplets.
        
        Returns:
            Tuple: ([anchor_batch, positive_batch, negative_batch], dummy_labels)
        """
        # Get batch of anchor image IDs
        batch_start = idx * self.batch_size
        batch_end = batch_start + self.batch_size
        anchor_ids = self.image_ids[batch_start:batch_end]
        
        # Generate triplets
        anchors = []
        positives = []
        negatives = []
        
        for anchor_id in anchor_ids:
            # Get anchor's article type
            anchor_type = self.metadata[
                self.metadata['id'] == anchor_id
            ]['articleType'].values[0]
            
            # Skip if type not in index (edge case)
            if anchor_type not in self.type_to_images:
                continue
            
            # Sample positive (same type, different image)
            positive_candidates = self.type_to_images[anchor_type]
            positive_candidates = positive_candidates[positive_candidates != anchor_id]
            
            if len(positive_candidates) == 0:
                continue
            
            positive_id = np.random.choice(positive_candidates)
            
            # Sample negative (different type)
            negative_type = np.random.choice(
                [t for t in self.article_types if t != anchor_type]
            )
            negative_id = np.random.choice(self.type_to_images[negative_type])
            
            # Load and preprocess images
            anchor_img = self._load_image(anchor_id)
            positive_img = self._load_image(positive_id)
            negative_img = self._load_image(negative_id)
            
            if anchor_img is not None and positive_img is not None and negative_img is not None:
                anchors.append(anchor_img)
                positives.append(positive_img)
                negatives.append(negative_img)
        
        # Convert to numpy arrays
        anchors = np.array(anchors)
        positives = np.array(positives)
        negatives = np.array(negatives)
        
        # Dummy labels (not used by triplet loss)
        dummy_labels = np.zeros((len(anchors), 1))
        
        return [anchors, positives, negatives], dummy_labels
    
    def _load_image(self, image_id):
        """
        Load and preprocess a single image.
        
        Returns:
            Preprocessed numpy array or None if load fails
        """
        img_path = os.path.join(self.images_dir, f"{image_id}.jpg")
        
        try:
            # Load image
            img = Image.open(img_path).convert('RGB')
            
            # Resize
            img = img.resize(self.img_size)
            
            # Convert to array
            img_array = img_to_array(img)
            
            # ResNet50 preprocessing (scales to [-1, 1])
            img_array = preprocess_input(img_array)
            
            return img_array
        
        except Exception as e:
            # Image might be corrupted or missing
            return None
    
    def on_epoch_end(self):
        """Shuffle data after each epoch."""
        if self.shuffle:
            np.random.shuffle(self.image_ids)


def prepare_training_data(styles_csv, images_dir, sample_size=10000, random_seed=42):
    """
    Sample images for training and prepare metadata.
    
    Args:
        styles_csv: Path to styles.csv
        images_dir: Path to images folder
        sample_size: Number of images to sample
        random_seed: For reproducibility
    
    Returns:
        Tuple: (sampled_image_ids, metadata_df)
    """
    print(f"Loading metadata from {styles_csv}...")
    df = pd.read_csv(styles_csv, on_bad_lines='skip')
    
    print(f"Total images in CSV: {len(df)}")
    
    # Filter: keep only images that exist on disk
    existing_ids = []
    for img_id in df['id'].values:
        img_path = os.path.join(images_dir, f"{img_id}.jpg")
        if os.path.exists(img_path):
            existing_ids.append(img_id)
    
    df = df[df['id'].isin(existing_ids)]
    print(f"Existing images on disk: {len(df)}")
    
    # Filter: keep only rows with valid articleType
    df = df.dropna(subset=['articleType'])
    print(f"Images with articleType: {len(df)}")
    
    # Sample for training
    np.random.seed(random_seed)
    if len(df) > sample_size:
        sampled_df = df.sample(n=sample_size, random_state=random_seed)
    else:
        sampled_df = df
    
    sampled_ids = sampled_df['id'].values
    
    print(f"✓ Sampled {len(sampled_ids)} images for training")
    print(f"✓ Article types distribution:")
    print(sampled_df['articleType'].value_counts().head(10))
    
    return sampled_ids, df


# Quick test
if __name__ == "__main__":
    # Test data preparation
    STYLES_CSV = "backend/data/styles.csv"
    IMAGES_DIR = "images"
    
    if os.path.exists(STYLES_CSV):
        sampled_ids, metadata = prepare_training_data(
            STYLES_CSV, IMAGES_DIR, sample_size=1000
        )
        
        # Test generator
        generator = TripletGenerator(
            image_ids=sampled_ids,
            metadata_df=metadata,
            images_dir=IMAGES_DIR,
            batch_size=8
        )
        
        print(f"\n✓ Generator ready: {len(generator)} batches per epoch")
        
        # Load one batch
        batch_x, batch_y = generator[0]
        anchors, positives, negatives = batch_x
        
        print(f"✓ Batch shapes:")
        print(f"  Anchors: {anchors.shape}")
        print(f"  Positives: {positives.shape}")
        print(f"  Negatives: {negatives.shape}")
    else:
        print(f"⚠ Dataset not found at {STYLES_CSV}")
        print("  Download from Kaggle and place in backend/data/")