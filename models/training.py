"""
VitaLink - Training Utilities
=============================
Training loops, callbacks, and optimization for ESP32 deployment.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
from pathlib import Path
from typing import Tuple, Optional, Dict
import json
import time


# =============================================================================
# Custom Callbacks
# =============================================================================

class ESP32MemoryCallback(callbacks.Callback):
    """Monitor model size for ESP32 compatibility during training."""
    
    def __init__(self, max_size_kb: float = 200):
        super().__init__()
        self.max_size_kb = max_size_kb
    
    def on_epoch_end(self, epoch, logs=None):
        total_params = sum([np.prod(w.shape) for w in self.model.weights])
        size_kb = total_params / 1024  # Int8 estimate
        
        if size_kb > self.max_size_kb:
            print(f"\n⚠️ Warning: Model size ({size_kb:.1f} KB) exceeds ESP32 limit ({self.max_size_kb} KB)")


class TrainingLogger(callbacks.Callback):
    """Log training progress with timing."""
    
    def __init__(self):
        super().__init__()
        self.epoch_start = None
    
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()
    
    def on_epoch_end(self, epoch, logs=None):
        duration = time.time() - self.epoch_start
        val_acc = logs.get('val_accuracy', logs.get('val_activity_output_accuracy', 0))
        train_acc = logs.get('accuracy', logs.get('activity_output_accuracy', 0))
        print(f"  Epoch {epoch+1}: train_acc={train_acc:.4f}, val_acc={val_acc:.4f}, time={duration:.1f}s")


# =============================================================================
# Training Functions
# =============================================================================

def create_callbacks(
    model_name: str,
    checkpoint_dir: Path,
    patience: int = 10
) -> list:
    """Create standard training callbacks."""
    
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    return [
        # Save best model
        callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / f'{model_name}_best.keras'),
            monitor='val_loss',
            save_best_only=True,
            verbose=0
        ),
        # Early stopping
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        # Learning rate reduction
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        # Custom callbacks
        ESP32MemoryCallback(),
        TrainingLogger()
    ]


def train_emg_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    checkpoint_dir: Path = Path('models/checkpoints')
) -> Dict:
    """
    Train EMG silent speech model.
    
    Returns:
        Training history dictionary
    """
    print("\n" + "="*60)
    print("Training EMG Silent Speech Model")
    print("="*60)
    print(f"Train samples: {len(X_train)}")
    print(f"Val samples: {len(X_val)}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    callbacks_list = create_callbacks('emg_model', checkpoint_dir)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks_list,
        verbose=0
    )
    
    # Final evaluation
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\n✅ Training complete!")
    print(f"   Final val_accuracy: {val_acc:.4f}")
    print(f"   Final val_loss: {val_loss:.4f}")
    
    return history.history


def train_wifi_model(
    model: keras.Model,
    X_train: np.ndarray,
    y_class_train: np.ndarray,
    y_bpm_train: np.ndarray,
    X_val: np.ndarray,
    y_class_val: np.ndarray,
    y_bpm_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    checkpoint_dir: Path = Path('models/checkpoints')
) -> Dict:
    """
    Train WiFi CSI multi-task model.
    
    Returns:
        Training history dictionary
    """
    print("\n" + "="*60)
    print("Training WiFi CSI Multi-Task Model")
    print("="*60)
    print(f"Train samples: {len(X_train)}")
    print(f"Val samples: {len(X_val)}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}")
    
    # Compile with multi-task losses
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            'activity_output': 'sparse_categorical_crossentropy',
            'bpm_output': 'mse'
        },
        loss_weights={
            'activity_output': 1.0,
            'bpm_output': 0.1  # Scale down MSE
        },
        metrics={
            'activity_output': 'accuracy',
            'bpm_output': 'mae'
        }
    )
    
    # Train
    callbacks_list = create_callbacks('wifi_model', checkpoint_dir)
    
    history = model.fit(
        X_train,
        {'activity_output': y_class_train, 'bpm_output': y_bpm_train},
        validation_data=(
            X_val,
            {'activity_output': y_class_val, 'bpm_output': y_bpm_val}
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks_list,
        verbose=0
    )
    
    # Final evaluation
    results = model.evaluate(
        X_val,
        {'activity_output': y_class_val, 'bpm_output': y_bpm_val},
        verbose=0
    )
    
    print(f"\n✅ Training complete!")
    print(f"   Activity accuracy: {results[3]:.4f}")
    print(f"   BPM MAE: {results[4]:.2f}")
    
    return history.history


# =============================================================================
# Model Export
# =============================================================================

def export_to_tflite(
    model: keras.Model,
    output_path: Path,
    quantize: bool = True
) -> Tuple[Path, float]:
    """
    Export model to TensorFlow Lite format for ESP32.
    
    Args:
        model: Trained Keras model
        output_path: Output .tflite file path
        quantize: Whether to apply int8 quantization
    
    Returns:
        (output_path, size_kb)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    if quantize:
        # Use dynamic range quantization (no representative dataset needed)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # Don't specify int8 target - let it use dynamic range quantization
    
    try:
        tflite_model = converter.convert()
    except Exception as e:
        print(f"⚠️ TFLite conversion failed: {str(e)[:100]}")
        print("   Saving Keras model instead...")
        keras_path = output_path.with_suffix('.keras')
        model.save(keras_path)
        size_kb = keras_path.stat().st_size / 1024
        print(f"✅ Saved Keras model to {keras_path} ({size_kb:.2f} KB)")
        return keras_path, size_kb
    
    # Save
    with open(output_path, 'wb') as f:
        f.write(tflite_model)
    
    size_kb = len(tflite_model) / 1024
    print(f"✅ Exported to {output_path} ({size_kb:.2f} KB)")
    
    return output_path, size_kb


def save_training_report(
    model_name: str,
    history: Dict,
    model_info: Dict,
    output_dir: Path
):
    """Save training report as JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    report = {
        'model_name': model_name,
        'model_info': model_info,
        'training_history': {k: [float(v) for v in vals] for k, vals in history.items()},
        'final_metrics': {
            'epochs_trained': len(history.get('loss', [])),
            'best_val_loss': float(min(history.get('val_loss', [999]))),
        }
    }
    
    report_path = output_dir / f'{model_name}_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"📄 Report saved to {report_path}")
