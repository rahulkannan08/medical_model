"""
VitaLink - Full Preprocessing Pipeline Runner
Run this to preprocess all data without Jupyter notebooks.
"""

import sys
import numpy as np
from pathlib import Path
from scipy import signal
from sklearn.decomposition import PCA

# Setup paths
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / 'simulation'))
from signal_simulators import EMGSimulator, WiFiCSISimulator

DATA_RAW = PROJECT_ROOT / 'data' / 'raw' / 'synthetic'
DATA_EMG = PROJECT_ROOT / 'data' / 'processed' / 'emg'
DATA_WIFI = PROJECT_ROOT / 'data' / 'processed' / 'wifi'

DATA_EMG.mkdir(parents=True, exist_ok=True)
DATA_WIFI.mkdir(parents=True, exist_ok=True)

EMG_LABELS = ["water", "pain", "yes", "no", "nurse", "noise"]
CSI_LABELS = ["normal_breathing", "rapid_breathing", "falling", "resting"]


# ============================================================================
# EMG Preprocessing
# ============================================================================

def bandpass_filter(data, lowcut=20, highcut=450, fs=1000, order=4):
    nyq = 0.5 * fs
    b, a = signal.butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return signal.filtfilt(b, a, data, axis=-1)

def notch_filter(data, freq=50, fs=1000, Q=30):
    b, a = signal.iirnotch(freq, Q, fs)
    filtered = signal.filtfilt(b, a, data, axis=-1)
    b60, a60 = signal.iirnotch(60, Q, fs)
    return signal.filtfilt(b60, a60, filtered, axis=-1)

def normalize_channels(data):
    result = np.zeros_like(data, dtype=np.float32)
    for i in range(data.shape[0]):
        for ch in range(data.shape[1]):
            channel = data[i, ch]
            mean, std = channel.mean(), channel.std() + 1e-8
            result[i, ch] = (channel - mean) / std
    return result

def preprocess_emg(X_raw):
    print("  [1/3] Band-pass filter (20-450 Hz)...")
    X = bandpass_filter(X_raw)
    print("  [2/3] Notch filter (50/60 Hz)...")
    X = notch_filter(X)
    print("  [3/3] Channel normalization...")
    X = normalize_channels(X)
    return X.astype(np.float32)


# ============================================================================
# WiFi CSI Preprocessing
# ============================================================================

def moving_average_denoise(data, window_size=5):
    kernel = np.ones(window_size) / window_size
    result = np.zeros_like(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[2]):
            result[i, :, j] = np.convolve(data[i, :, j], kernel, mode='same')
    return result

def temporal_normalize(data):
    result = np.zeros_like(data, dtype=np.float32)
    for i in range(data.shape[0]):
        mean = data[i].mean()
        std = data[i].std() + 1e-8
        result[i] = (data[i] - mean) / std
    return result

def preprocess_wifi(X_raw):
    print("  [1/2] Moving average denoising...")
    X = moving_average_denoise(X_raw, window_size=3)
    print("  [2/2] Temporal normalization...")
    X = temporal_normalize(X)
    return X.astype(np.float32)


# ============================================================================
# Dataset Splitting
# ============================================================================

def split_dataset(X, y, train_ratio=0.7, val_ratio=0.15, seed=42):
    np.random.seed(seed)
    n = len(X)
    indices = np.random.permutation(n)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    return {
        'train': (X[train_idx], y[train_idx]),
        'val': (X[val_idx], y[val_idx]),
        'test': (X[test_idx], y[test_idx])
    }


# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    print("="*60)
    print("VitaLink Preprocessing Pipeline")
    print("="*60)
    
    # Load synthetic data
    print("\n[1] Loading synthetic data...")
    X_emg = np.load(DATA_RAW / 'emg_X.npy')
    y_emg = np.load(DATA_RAW / 'emg_y.npy')
    X_csi = np.load(DATA_RAW / 'csi_X.npy')
    y_csi = np.load(DATA_RAW / 'csi_y_class.npy')
    y_bpm = np.load(DATA_RAW / 'csi_y_bpm.npy')
    
    print(f"    EMG: {X_emg.shape}")
    print(f"    CSI: {X_csi.shape}")
    
    # Preprocess EMG
    print("\n[2] Preprocessing EMG...")
    X_emg_proc = preprocess_emg(X_emg)
    
    # Encode EMG labels
    label_to_idx = {label: i for i, label in enumerate(EMG_LABELS)}
    y_emg_enc = np.array([label_to_idx.get(str(l), 5) for l in y_emg])
    
    # Preprocess WiFi CSI
    print("\n[3] Preprocessing WiFi CSI...")
    X_csi_proc = preprocess_wifi(X_csi)
    
    # Encode CSI labels
    csi_label_to_idx = {label: i for i, label in enumerate(CSI_LABELS)}
    y_csi_enc = np.array([csi_label_to_idx.get(str(l), 3) for l in y_csi])
    
    # Split datasets
    print("\n[4] Creating train/val/test splits (70/15/15)...")
    emg_splits = split_dataset(X_emg_proc, y_emg_enc)
    csi_splits = split_dataset(X_csi_proc, y_csi_enc)
    
    # Save EMG
    print("\n[5] Saving processed data...")
    np.save(DATA_EMG / 'X.npy', X_emg_proc)
    np.save(DATA_EMG / 'y.npy', y_emg_enc)
    for split_name, (X, y) in emg_splits.items():
        np.save(DATA_EMG / f'emg_X_{split_name}.npy', X)
        np.save(DATA_EMG / f'emg_y_{split_name}.npy', y)
    
    # Save WiFi CSI
    np.save(DATA_WIFI / 'X.npy', X_csi_proc)
    np.save(DATA_WIFI / 'y_class.npy', y_csi_enc)
    np.save(DATA_WIFI / 'y_bpm.npy', y_bpm)
    for split_name, (X, y) in csi_splits.items():
        np.save(DATA_WIFI / f'wifi_X_{split_name}.npy', X)
        np.save(DATA_WIFI / f'wifi_y_{split_name}.npy', y)
    
    # Summary
    print("\n" + "="*60)
    print("✅ PREPROCESSING COMPLETE")
    print("="*60)
    print(f"\nEMG Dataset:")
    print(f"  Total: {X_emg_proc.shape[0]} samples")
    print(f"  Train: {emg_splits['train'][0].shape[0]}")
    print(f"  Val:   {emg_splits['val'][0].shape[0]}")
    print(f"  Test:  {emg_splits['test'][0].shape[0]}")
    print(f"  Saved: {DATA_EMG}")
    
    print(f"\nWiFi CSI Dataset:")
    print(f"  Total: {X_csi_proc.shape[0]} samples")
    print(f"  Train: {csi_splits['train'][0].shape[0]}")
    print(f"  Val:   {csi_splits['val'][0].shape[0]}")
    print(f"  Test:  {csi_splits['test'][0].shape[0]}")
    print(f"  Saved: {DATA_WIFI}")
    
    print("\n🚀 Ready for Phase 2: Model Training!")
    print("="*60)


if __name__ == "__main__":
    main()
