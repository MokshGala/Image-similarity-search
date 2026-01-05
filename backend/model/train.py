"""
Training Script for Triplet Network

Philosophy:
- Train ONCE with 10K images
- 3 epochs only (metric learning converges fast)
- Save model for reuse (never retrain in production)
- Monitor triplet accuracy (should reach 85%+)

Why so few epochs?
- Triplet loss has strong learning signal
- 10K images * 3 epochs = 30K gradient updates (enough)
- Overfitting risk if we train longer
- Production systems value speed over perfection
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from model.triplet_model import TripletModel
from model.triplet_loss import triplet_loss_function, TripletAccuracy
from model import (
    BATCH_SIZE, EPOCHS, LEARNING_RATE, TRAIN_SAMPLE_SIZE,
    MODEL_SAVE_PATH, STYLES_CSV, IMAGES_DIR, IMG_SHAPE
)

# Import generator from scripts
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from scripts.triplet_generator import TripletGenerator, prepare_training_data


def train_triplet_network():
    """
    Main training function.
    
    Steps:
    1. Prepare data (sample 10K images)
    2. Build triplet network
    3. Compile with triplet loss
    4. Train with generator
    5. Save embedding model
    """
    
    print("="*60)
    print("TRIPLET NETWORK TRAINING")
    print("="*60)
    
    # GPU configuration (use GPU if available)
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✓ GPU available: {gpus[0].name}")
        try:
            tf.config.experimental.set_memory_growth(gpus[0], True)
        except:
            pass
    else:
        print("✓ Using CPU (training will be slower)")
    
    # Step 1: Prepare training data
    print("\n[1/5] Preparing training data...")
    sampled_ids, metadata_df = prepare_training_data(
        styles_csv=STYLES_CSV,
        images_dir=IMAGES_DIR,
        sample_size=TRAIN_SAMPLE_SIZE
    )
    
    # Split into train/val (90/10)
    split_idx = int(0.9 * len(sampled_ids))
    train_ids = sampled_ids[:split_idx]
    val_ids = sampled_ids[split_idx:]
    
    print(f"✓ Train: {len(train_ids)} images")
    print(f"✓ Val: {len(val_ids)} images")
    
    # Step 2: Create data generators
    print("\n[2/5] Creating data generators...")
    train_generator = TripletGenerator(
        image_ids=train_ids,
        metadata_df=metadata_df,
        images_dir=IMAGES_DIR,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    val_generator = TripletGenerator(
        image_ids=val_ids,
        metadata_df=metadata_df,
        images_dir=IMAGES_DIR,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    print(f"✓ Train batches per epoch: {len(train_generator)}")
    print(f"✓ Val batches per epoch: {len(val_generator)}")
    
    # Step 3: Build model
    print("\n[3/5] Building triplet network...")
    model_builder = TripletModel(embedding_dim=128, input_shape=IMG_SHAPE)
    triplet_model = model_builder.build_triplet_model()
    
    print(f"✓ Total parameters: {triplet_model.count_params():,}")
    print(f"✓ Trainable parameters: {sum([tf.size(w).numpy() for w in triplet_model.trainable_weights]):,}")
    
    # Step 4: Compile model
    print("\n[4/5] Compiling model...")
    triplet_model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=triplet_loss_function(margin=0.5),
        metrics=[TripletAccuracy()]
    )
    
    # Callbacks
    callbacks = [
        # Save best model based on validation loss
        ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=1
        ),
        
        # Reduce learning rate if loss plateaus
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        ),
        
        # Stop if not improving
        EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    # Step 5: Train!
    print("\n[5/5] Training model...")
    print(f"Configuration:")
    print(f"  - Epochs: {EPOCHS}")
    print(f"  - Batch size: {BATCH_SIZE}")
    print(f"  - Learning rate: {LEARNING_RATE}")
    print(f"  - Training samples: {len(train_ids)}")
    print()
    
    history = triplet_model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save the embedding model separately (for inference)
    print("\n" + "="*60)
    print("Saving embedding model...")
    embedding_model = model_builder.get_embedding_model()
    
    # Extract just the embedding model from the triplet model
    embedding_model_path = MODEL_SAVE_PATH.replace('.h5', '_inference.h5')
    embedding_model.save(embedding_model_path)
    
    print(f"✓ Triplet model saved: {MODEL_SAVE_PATH}")
    print(f"✓ Embedding model saved: {embedding_model_path}")
    
    # Training summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Final train loss: {history.history['loss'][-1]:.4f}")
    print(f"Final train accuracy: {history.history['triplet_accuracy'][-1]:.2%}")
    print(f"Final val loss: {history.history['val_loss'][-1]:.4f}")
    print(f"Final val accuracy: {history.history['val_triplet_accuracy'][-1]:.2%}")
    print()
    
    # Interpretation guide
    print("What these metrics mean:")
    print("  - Loss < 0.3: Good, model learned meaningful distances")
    print("  - Loss > 0.5: Poor, model struggling to separate triplets")
    print("  - Accuracy > 85%: Great, most triplets correctly ordered")
    print("  - Accuracy < 70%: Concerning, model may need tuning")
    print()
    
    return history


if __name__ == "__main__":
    # Ensure save directory exists
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    
    # Run training
    history = train_triplet_network()
    
    print("\n✓ Model ready for embedding extraction!")
    print("  Next step: Run scripts/extract_embeddings.py")