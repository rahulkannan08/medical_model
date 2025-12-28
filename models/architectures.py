"""
VitaLink - Model Architectures
================================
ESP32-optimized neural networks for medical IoT applications.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from typing import Tuple, Optional


# =============================================================================
# EMG Silent Speech Model (Lightweight CNN)
# =============================================================================

def create_emg_model(
    input_shape: Tuple[int, int] = (2, 2000),
    num_classes: int = 6,
    filters: list = [16, 32, 64],
    dense_units: int = 64,
    dropout_rate: float = 0.3
) -> Model:
    """
    Create lightweight CNN for EMG-based silent speech recognition.
    
    Target: ESP32 deployment (<100KB model size)
    
    Args:
        input_shape: (channels, samples) = (2, 2000)
        num_classes: Number of speech classes (6)
        filters: Conv1D filter sizes
        dense_units: Dense layer units
        dropout_rate: Dropout rate
    
    Returns:
        Keras Model
    """
    inputs = layers.Input(shape=input_shape, name='emg_input')
    
    # Transpose to (samples, channels) for Conv1D
    x = layers.Permute((2, 1))(inputs)  # (2000, 2)
    
    # Convolutional blocks with pooling
    for i, f in enumerate(filters):
        x = layers.Conv1D(
            filters=f,
            kernel_size=7 if i == 0 else 5,
            padding='same',
            kernel_regularizer=regularizers.l2(1e-4),
            name=f'conv_{i+1}'
        )(x)
        x = layers.BatchNormalization(name=f'bn_{i+1}')(x)
        x = layers.ReLU(name=f'relu_{i+1}')(x)
        x = layers.MaxPooling1D(pool_size=4, name=f'pool_{i+1}')(x)
        x = layers.Dropout(dropout_rate, name=f'drop_{i+1}')(x)
    
    # Global pooling
    x = layers.GlobalAveragePooling1D(name='gap')(x)
    
    # Dense layers
    x = layers.Dense(dense_units, name='dense_1')(x)
    x = layers.BatchNormalization(name='bn_dense')(x)
    x = layers.ReLU(name='relu_dense')(x)
    x = layers.Dropout(dropout_rate, name='drop_dense')(x)
    
    # Output
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs, outputs, name='EMG_SilentSpeech')
    return model


# =============================================================================
# WiFi CSI Multi-Task Model (Breathing + Fall Detection)
# =============================================================================

def create_wifi_model(
    input_shape: Tuple[int, int] = (50, 10),
    num_classes: int = 4,
    conv_filters: list = [16, 32],
    lstm_units: int = 32,
    dense_units: int = 32,
    dropout_rate: float = 0.3
) -> Model:
    """
    Create multi-task CNN-LSTM for WiFi CSI analysis.
    
    Task 1: Activity classification (4 classes)
    Task 2: BPM regression (12-30)
    
    Target: ESP32 deployment (<150KB model size)
    
    Args:
        input_shape: (time_steps, features) = (50, 10)
        num_classes: Activity classes (4)
        conv_filters: Conv1D filter sizes
        lstm_units: LSTM hidden units
        dense_units: Dense layer units
        dropout_rate: Dropout rate
    
    Returns:
        Keras Model with dual outputs
    """
    inputs = layers.Input(shape=input_shape, name='csi_input')
    
    # Convolutional feature extraction
    x = inputs
    for i, f in enumerate(conv_filters):
        x = layers.Conv1D(
            filters=f,
            kernel_size=3,
            padding='same',
            kernel_regularizer=regularizers.l2(1e-4),
            name=f'conv_{i+1}'
        )(x)
        x = layers.BatchNormalization(name=f'bn_{i+1}')(x)
        x = layers.ReLU(name=f'relu_{i+1}')(x)
        if i < len(conv_filters) - 1:
            x = layers.MaxPooling1D(pool_size=2, name=f'pool_{i+1}')(x)
    
    # LSTM for temporal patterns
    x = layers.LSTM(lstm_units, return_sequences=False, name='lstm')(x)
    x = layers.Dropout(dropout_rate, name='drop_lstm')(x)
    
    # Shared dense layer
    shared = layers.Dense(dense_units, name='shared_dense')(x)
    shared = layers.BatchNormalization(name='bn_shared')(shared)
    shared = layers.ReLU(name='relu_shared')(shared)
    shared = layers.Dropout(dropout_rate, name='drop_shared')(shared)
    
    # Classification head (activity)
    class_out = layers.Dense(num_classes, activation='softmax', name='activity_output')(shared)
    
    # Regression head (BPM)
    bpm_out = layers.Dense(1, activation='linear', name='bpm_output')(shared)
    
    model = Model(inputs, [class_out, bpm_out], name='WiFi_CSI_MultiTask')
    return model


# =============================================================================
# Model Utilities
# =============================================================================

def get_model_summary(model: Model) -> dict:
    """Get model size and layer information."""
    trainable = int(np.sum([np.prod(w.shape) for w in model.trainable_weights]))
    non_trainable = int(np.sum([np.prod(w.shape) for w in model.non_trainable_weights]))
    total = trainable + non_trainable
    
    # Estimate sizes
    float32_kb = (total * 4) / 1024
    int8_kb = total / 1024
    
    return {
        'name': model.name,
        'trainable_params': trainable,
        'non_trainable_params': non_trainable,
        'total_params': total,
        'size_float32_kb': float32_kb,
        'size_int8_kb': int8_kb,
        'esp32_compatible': int8_kb < 200  # Conservative limit
    }


def print_model_info(model: Model):
    """Print model information."""
    info = get_model_summary(model)
    print(f"\n{'='*50}")
    print(f"Model: {info['name']}")
    print(f"{'='*50}")
    print(f"Trainable params:     {info['trainable_params']:,}")
    print(f"Non-trainable params: {info['non_trainable_params']:,}")
    print(f"Total params:         {info['total_params']:,}")
    print(f"Size (Float32):       {info['size_float32_kb']:.2f} KB")
    print(f"Size (Int8):          {info['size_int8_kb']:.2f} KB")
    print(f"ESP32 Compatible:     {'✅ Yes' if info['esp32_compatible'] else '❌ No'}")
    print(f"{'='*50}")


# =============================================================================
# Test Models
# =============================================================================

if __name__ == "__main__":
    print("VitaLink Model Architectures")
    print("="*50)
    
    # Create EMG model
    print("\n[1] EMG Silent Speech Model")
    emg_model = create_emg_model()
    print_model_info(emg_model)
    emg_model.summary()
    
    # Create WiFi CSI model
    print("\n[2] WiFi CSI Multi-Task Model")
    wifi_model = create_wifi_model()
    print_model_info(wifi_model)
    wifi_model.summary()
