"""
Triplet Loss Implementation

Goal: Learn embeddings where:
- d(anchor, positive) < d(anchor, negative) + margin

Intuition:
- Similar images (same product type) should be close in embedding space
- Dissimilar images (different product types) should be far apart
"""

import tensorflow as tf


class TripletLoss(tf.keras.losses.Loss):
    """
    Triplet Loss with margin.
    
    Formula:
        L = max(0, d(a,p) - d(a,n) + margin)
    
    Where:
        - d(a,p) = distance between anchor and positive
        - d(a,n) = distance between anchor and negative
        - margin = minimum separation we want between positive and negative
    
    Why margin=0.5?
    - Small margin (0.2): Easy to satisfy, weak learning signal
    - Large margin (1.0): Hard to satisfy, might not converge
    - 0.5: Industry standard, good balance
    """
    
    def __init__(self, margin=0.5, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin
    
    def call(self, y_true, y_pred):
        """
        Args:
            y_true: Not used (triplet loss doesn't need labels)
            y_pred: Concatenated embeddings [anchor, positive, negative]
                    Shape: (batch_size, 3 * embedding_dim)
        
        Returns:
            Scalar loss value
        """
        # Split concatenated embeddings
        embedding_dim = tf.shape(y_pred)[1] // 3
        
        anchor = y_pred[:, :embedding_dim]
        positive = y_pred[:, embedding_dim:2*embedding_dim]
        negative = y_pred[:, 2*embedding_dim:]
        
        # Calculate distances (L2 distance)
        # Since embeddings are L2-normalized, this is equivalent to:
        # distance = 2 - 2*cosine_similarity
        positive_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        negative_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        # Triplet loss: push positive closer, negative farther
        loss = tf.maximum(0.0, positive_dist - negative_dist + self.margin)
        
        return tf.reduce_mean(loss)


def triplet_loss_function(margin=0.5):
    """
    Factory function to create triplet loss.
    Useful for model.compile()
    """
    def loss(y_true, y_pred):
        embedding_dim = tf.shape(y_pred)[1] // 3
        
        anchor = y_pred[:, :embedding_dim]
        positive = y_pred[:, embedding_dim:2*embedding_dim]
        negative = y_pred[:, 2*embedding_dim:]
        
        positive_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        negative_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        triplet_loss = tf.maximum(0.0, positive_dist - negative_dist + margin)
        
        return tf.reduce_mean(triplet_loss)
    
    return loss


# Metrics for monitoring training
class TripletAccuracy(tf.keras.metrics.Metric):
    """
    Percentage of triplets where d(a,p) < d(a,n)
    
    This tells us: "How many triplets are correctly ordered?"
    - 100% = perfect, all positives closer than negatives
    - 50% = random, model isn't learning
    - <50% = something is very wrong
    """
    
    def __init__(self, name='triplet_accuracy', **kwargs):
        super().__init__(name=name, **kwargs)
        self.correct = self.add_weight(name='correct', initializer='zeros')
        self.total = self.add_weight(name='total', initializer='zeros')
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        embedding_dim = tf.shape(y_pred)[1] // 3
        
        anchor = y_pred[:, :embedding_dim]
        positive = y_pred[:, embedding_dim:2*embedding_dim]
        negative = y_pred[:, 2*embedding_dim:]
        
        positive_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        negative_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        # Count how many times positive is closer than negative
        correct = tf.cast(positive_dist < negative_dist, tf.float32)
        
        self.correct.assign_add(tf.reduce_sum(correct))
        self.total.assign_add(tf.cast(tf.shape(y_pred)[0], tf.float32))
    
    def result(self):
        return self.correct / self.total
    
    def reset_state(self):
        self.correct.assign(0)
        self.total.assign(0)


# Quick test
if __name__ == "__main__":
    import numpy as np
    
    print("Testing Triplet Loss...")
    
    # Create dummy embeddings (batch_size=4, embedding_dim=8)
    batch_size = 4
    embedding_dim = 8
    
    # Simulate: anchor close to positive, far from negative
    anchor = np.random.randn(batch_size, embedding_dim).astype(np.float32)
    positive = anchor + 0.1 * np.random.randn(batch_size, embedding_dim).astype(np.float32)
    negative = anchor + 2.0 * np.random.randn(batch_size, embedding_dim).astype(np.float32)
    
    # Concatenate as model output
    y_pred = np.concatenate([anchor, positive, negative], axis=1)
    y_true = np.zeros((batch_size, 1))  # Dummy, not used
    
    # Calculate loss
    loss_fn = TripletLoss(margin=0.5)
    loss_value = loss_fn(y_true, y_pred)
    
    print(f"✓ Loss value: {loss_value.numpy():.4f}")
    print(f"✓ Expected: Low loss (positive close, negative far)")
    
    # Test accuracy metric
    acc_metric = TripletAccuracy()
    acc_metric.update_state(y_true, y_pred)
    print(f"✓ Triplet Accuracy: {acc_metric.result().numpy():.2%}")
    print(f"✓ Expected: High accuracy (>90%)")