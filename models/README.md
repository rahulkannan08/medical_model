# VitaLink Models

## Overview
This directory will contain trained models for the VitaLink medical IoT system.

## Planned Models

### 1. Silent Speech Recognition (EMG-based)
- **Input**: 2-channel throat EMG signals
- **Output**: 6 classes ["water", "pain", "yes", "no", "nurse", "noise"]
- **Architecture**: Lightweight CNN optimized for ESP32
- **Target Size**: < 100KB

### 2. Breathing Rate + Fall Detection (WiFi CSI-based)
- **Input**: WiFi CSI amplitude data
- **Output**: 
  - Classification: ["normal_breathing", "rapid_breathing", "falling", "resting"]
  - Regression: BPM (12-30)
- **Architecture**: Multi-task CNN-LSTM
- **Target Size**: < 150KB

## ESP32 Constraints
- RAM: ~320KB available
- Flash: ~4MB available
- Processing: 240MHz dual-core

## Model Training (Phase 2)
Models will be trained in Phase 2 after data preprocessing is complete.
