# VitaLink Deployment

## Overview
This directory will contain ESP32 deployment files for the VitaLink system.

## Deployment Targets

### ESP32 Specifications
- **Processor**: Xtensa LX6 240MHz dual-core
- **RAM**: 520KB SRAM (320KB usable)
- **Flash**: 4MB
- **WiFi**: 802.11 b/g/n
- **Power**: 3.3V operation

### Planned Deployment Files
1. `esp32_emg_inference.ino` - EMG-based silent speech recognition
2. `esp32_csi_inference.ino` - WiFi CSI breathing/fall detection
3. `vitalink_combined.ino` - Combined system
4. `tflite_models/` - TensorFlow Lite model files

## Model Optimization Pipeline
1. TensorFlow → TensorFlow Lite conversion
2. Int8 quantization for ESP32
3. Model pruning (target: <50% original size)
4. Inference time optimization (<100ms)

## Memory Budget
| Component | RAM (KB) | Flash (KB) |
|-----------|----------|------------|
| EMG Model | 50 | 100 |
| CSI Model | 75 | 150 |
| Buffers | 100 | - |
| System | 95 | 200 |
| **Total** | **320** | **450** |

## Deployment (Phase 3)
ESP32 deployment will be implemented in Phase 3 after model training.
