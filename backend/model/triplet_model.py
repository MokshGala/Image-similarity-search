"""
Triplet Network for Image Similarity Learning

Architecture:
- Shared ResNet50 backbone (pretrained on ImageNet)
- Custom embedding head (GlobalAveragePooling + Dense)
- L2-normalized 128-dim embeddings
"""

import tensorflow as tf
from keras import layers, models, applications


class TripletModel:
    """
    Builds and manages the triplet network architecture.
    
    Key decisions:
    - ResNet50: Good balance of accuracy vs speed
    - 128-dim embeddings: Compact yet expressive (industry standard)
    - L2 normalization: Required for cosine similarity
    - Fine-tune last 20 layers: Adapt to fashion domain
    """
    
    def __init__(self, embedding_dim=128, input_shape=(224, 224, 3)):
        self.embedding_dim = embedding_dim
        self.input_shape = input_shape
        self.embedding_model = None
        self.triplet_model = None
        
    def build_embedding_model(self):
        """
        Creates the shared embedding network (used for all 3 inputs).
        
        Returns:
            Keras Model that takes an image and outputs a normalized embedding
        """
        # Load pretrained ResNet50 (without top classification layer)
        base_model = applications.ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze early layers (generic features)
        # Fine-tune later layers (domain-specific features)
        for layer in base_model.layers[:-20]:
            layer.trainable = False
        
        # Build embedding head
        inputs = layers.Input(shape=self.input_shape, name='image_input')
        
        # Extract features using ResNet50
        x = base_model(inputs, training=False)
        
        # Reduce spatial dimensions
        x = layers.GlobalAveragePooling2D()(x)
        
        # Add bottleneck layer (optional, helps with generalization)
        x = layers.Dense(256, activation='relu', name='bottleneck')(x)
        x = layers.Dropout(0.3)(x)
        
        # Final embedding layer (no activation - we want raw embeddings)
        embeddings = layers.Dense(self.embedding_dim, name='embeddings')(x)
        
        # L2 normalize (CRITICAL: enables cosine similarity)
        embeddings = layers.Lambda(
            lambda x: tf.nn.l2_normalize(x, axis=1),
            name='l2_normalize'
        )(embeddings)
        
        self.embedding_model = models.Model(inputs=inputs, outputs=embeddings, name='embedding_model')
        
        return self.embedding_model
    
    def build_triplet_model(self):
        """
        Creates the full triplet network with 3 inputs sharing the same embedding model.
        
        Returns:
            Keras Model with 3 inputs (anchor, positive, negative)
            Outputs: 3 embeddings for loss calculation
        """
        if self.embedding_model is None:
            self.build_embedding_model()
        
        # Define 3 input branches (same preprocessing)
        anchor_input = layers.Input(shape=self.input_shape, name='anchor')
        positive_input = layers.Input(shape=self.input_shape, name='positive')
        negative_input = layers.Input(shape=self.input_shape, name='negative')
        
        # Share the same embedding model across all 3 branches
        # This is the "Siamese" part - weights are shared
        anchor_embedding = self.embedding_model(anchor_input)
        positive_embedding = self.embedding_model(positive_input)
        negative_embedding = self.embedding_model(negative_input)
        
        # Concatenate for loss calculation (not actually used for inference)
        outputs = layers.Concatenate(name='triplet_output')([
            anchor_embedding,
            positive_embedding,
            negative_embedding
        ])
        
        self.triplet_model = models.Model(
            inputs=[anchor_input, positive_input, negative_input],
            outputs=outputs,
            name='triplet_network'
        )
        
        return self.triplet_model
    
    def get_embedding_model(self):
        """Returns the embedding model for inference (single input)."""
        if self.embedding_model is None:
            self.build_embedding_model()
        return self.embedding_model
    
    def summary(self):
        """Print model architecture."""
        if self.triplet_model is not None:
            print("\n=== TRIPLET MODEL ===")
            self.triplet_model.summary()
        if self.embedding_model is not None:
            print("\n=== EMBEDDING MODEL (for inference) ===")
            self.embedding_model.summary()


def load_embedding_model(model_path):
    """
    Load a trained embedding model from disk.
    
    Args:
        model_path: Path to saved .h5 model file
        
    Returns:
        Loaded Keras model ready for inference
    """
    return models.load_model(model_path, compile=False)


# Quick test
if __name__ == "__main__":
    print("Building Triplet Network...")
    
    model_builder = TripletModel(embedding_dim=128)
    
    # Build both models
    triplet_model = model_builder.build_triplet_model()
    embedding_model = model_builder.get_embedding_model()
    
    print(f"\n✓ Triplet model: {triplet_model.count_params():,} total parameters")
    print(f"✓ Embedding output shape: {embedding_model.output_shape}")
    print(f"✓ Trainable params: {sum([tf.size(w).numpy() for w in triplet_model.trainable_weights]):,}")