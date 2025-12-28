"""
VitaLink - Phase 2: Model Training
===================================
Train EMG and WiFi CSI models for ESP32 deployment.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras

# Setup paths
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / 'models'))

from architectures import create_emg_model, create_wifi_model, print_model_info, get_model_summary
from training import train_emg_model, train_wifi_model, export_to_tflite, save_training_report

# Paths
DATA_EMG = PROJECT_ROOT / 'data' / 'processed' / 'emg'
DATA_WIFI = PROJECT_ROOT / 'data' / 'processed' / 'wifi'
MODELS_DIR = PROJECT_ROOT / 'models'
CHECKPOINTS_DIR = MODELS_DIR / 'checkpoints'
TFLITE_DIR = MODELS_DIR / 'tflite'

# Labels
EMG_LABELS = ["water", "pain", "yes", "no", "nurse", "noise"]
CSI_LABELS = ["normal_breathing", "rapid_breathing", "falling", "resting"]


def load_emg_data():
    """Load preprocessed EMG datasets."""
    print("\n[EMG] Loading data...")
    X_train = np.load(DATA_EMG / 'emg_X_train.npy')
    y_train = np.load(DATA_EMG / 'emg_y_train.npy')
    X_val = np.load(DATA_EMG / 'emg_X_val.npy')
    y_val = np.load(DATA_EMG / 'emg_y_val.npy')
    X_test = np.load(DATA_EMG / 'emg_X_test.npy')
    y_test = np.load(DATA_EMG / 'emg_y_test.npy')
    
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def load_wifi_data():
    """Load preprocessed WiFi CSI datasets."""
    print("\n[WiFi CSI] Loading data...")
    X_train = np.load(DATA_WIFI / 'wifi_X_train.npy')
    y_train = np.load(DATA_WIFI / 'wifi_y_train.npy')
    X_val = np.load(DATA_WIFI / 'wifi_X_val.npy')
    y_val = np.load(DATA_WIFI / 'wifi_y_val.npy')
    X_test = np.load(DATA_WIFI / 'wifi_X_test.npy')
    y_test = np.load(DATA_WIFI / 'wifi_y_test.npy')
    
    # Load BPM labels (use same split ratios)
    y_bpm_all = np.load(DATA_WIFI / 'y_bpm.npy')
    n_train = len(y_train)
    n_val = len(y_val)
    y_bpm_train = y_bpm_all[:n_train]
    y_bpm_val = y_bpm_all[n_train:n_train+n_val]
    y_bpm_test = y_bpm_all[n_train+n_val:n_train+n_val+len(y_test)]
    
    print(f"  Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return (X_train, y_train, y_bpm_train), (X_val, y_val, y_bpm_val), (X_test, y_test, y_bpm_test)


def evaluate_emg_model(model, X_test, y_test):
    """Evaluate EMG model on test set."""
    print("\n[EMG] Test Evaluation:")
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Accuracy: {acc:.4f}")
    print(f"  Test Loss: {loss:.4f}")
    
    # Per-class accuracy
    y_pred = model.predict(X_test, verbose=0).argmax(axis=1)
    print("\n  Per-class accuracy:")
    for i, label in enumerate(EMG_LABELS):
        mask = y_test == i
        if mask.sum() > 0:
            class_acc = (y_pred[mask] == i).mean()
            print(f"    {label}: {class_acc:.4f} ({mask.sum()} samples)")
    
    return {'test_accuracy': float(acc), 'test_loss': float(loss)}


def evaluate_wifi_model(model, X_test, y_class_test, y_bpm_test):
    """Evaluate WiFi CSI model on test set."""
    print("\n[WiFi CSI] Test Evaluation:")
    results = model.evaluate(
        X_test,
        {'activity_output': y_class_test, 'bpm_output': y_bpm_test},
        verbose=0
    )
    
    print(f"  Activity Accuracy: {results[3]:.4f}")
    print(f"  BPM MAE: {results[4]:.2f}")
    
    # Predictions
    y_class_pred, y_bpm_pred = model.predict(X_test, verbose=0)
    y_class_pred = y_class_pred.argmax(axis=1)
    
    print("\n  Per-class accuracy:")
    for i, label in enumerate(CSI_LABELS):
        mask = y_class_test == i
        if mask.sum() > 0:
            class_acc = (y_class_pred[mask] == i).mean()
            print(f"    {label}: {class_acc:.4f} ({mask.sum()} samples)")
    
    return {'activity_accuracy': float(results[3]), 'bpm_mae': float(results[4])}


def main():
    print("="*60)
    print("VitaLink - Phase 2: Model Training")
    print("="*60)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
    
    # =========================================================================
    # 1. EMG Model Training
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 1: EMG Silent Speech Model")
    print("="*60)
    
    # Load data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_emg_data()
    
    # Create model
    emg_model = create_emg_model(
        input_shape=(2, 2000),
        num_classes=6,
        filters=[16, 32, 64],
        dense_units=64,
        dropout_rate=0.3
    )
    print_model_info(emg_model)
    
    # Train
    emg_history = train_emg_model(
        emg_model,
        X_train, y_train,
        X_val, y_val,
        epochs=30,
        batch_size=32,
        checkpoint_dir=CHECKPOINTS_DIR
    )
    
    # Evaluate
    emg_test_results = evaluate_emg_model(emg_model, X_test, y_test)
    
    # Export to TFLite
    emg_tflite_path, emg_size = export_to_tflite(
        emg_model,
        TFLITE_DIR / 'emg_model.tflite',
        quantize=True
    )
    
    # Save report
    save_training_report(
        'emg_model',
        emg_history,
        get_model_summary(emg_model),
        MODELS_DIR / 'reports'
    )
    
    # =========================================================================
    # 2. WiFi CSI Model Training
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 2: WiFi CSI Multi-Task Model")
    print("="*60)
    
    # Load data
    (X_train, y_train, y_bpm_train), (X_val, y_val, y_bpm_val), (X_test, y_test, y_bpm_test) = load_wifi_data()
    
    # Create model
    wifi_model = create_wifi_model(
        input_shape=(50, 10),
        num_classes=4,
        conv_filters=[16, 32],
        lstm_units=32,
        dense_units=32,
        dropout_rate=0.3
    )
    print_model_info(wifi_model)
    
    # Train
    wifi_history = train_wifi_model(
        wifi_model,
        X_train, y_train, y_bpm_train,
        X_val, y_val, y_bpm_val,
        epochs=30,
        batch_size=32,
        checkpoint_dir=CHECKPOINTS_DIR
    )
    
    # Evaluate
    wifi_test_results = evaluate_wifi_model(wifi_model, X_test, y_test, y_bpm_test)
    
    # Export to TFLite
    wifi_tflite_path, wifi_size = export_to_tflite(
        wifi_model,
        TFLITE_DIR / 'wifi_model.tflite',
        quantize=True
    )
    
    # Save report
    save_training_report(
        'wifi_model',
        wifi_history,
        get_model_summary(wifi_model),
        MODELS_DIR / 'reports'
    )
    
    # =========================================================================
    # 3. Final Summary
    # =========================================================================
    print("\n" + "="*60)
    print("✅ PHASE 2 COMPLETE: MODEL TRAINING")
    print("="*60)
    
    print("\n📊 EMG Silent Speech Model:")
    print(f"   Test Accuracy: {emg_test_results['test_accuracy']:.4f}")
    print(f"   TFLite Size: {emg_size:.2f} KB")
    print(f"   Saved: {emg_tflite_path}")
    
    print("\n📊 WiFi CSI Multi-Task Model:")
    print(f"   Activity Accuracy: {wifi_test_results['activity_accuracy']:.4f}")
    print(f"   BPM MAE: {wifi_test_results['bpm_mae']:.2f}")
    print(f"   TFLite Size: {wifi_size:.2f} KB")
    print(f"   Saved: {wifi_tflite_path}")
    
    print("\n🔌 ESP32 Compatibility:")
    total_size = emg_size + wifi_size
    print(f"   Combined model size: {total_size:.2f} KB")
    print(f"   Flash budget (4MB): {'✅ OK' if total_size < 1000 else '❌ Exceeds'}")
    
    print("\n🚀 Ready for Phase 3: ESP32 Deployment!")
    print("="*60)


if __name__ == "__main__":
    main()
