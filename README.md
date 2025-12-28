# 🏥 VitaLink - Medical IoT ML Pipeline

<p align="center">
  <strong>ESP32-Deployable Medical IoT System for Hackathon</strong><br>
  Silent Speech Recognition (EMG) + Breathing/Fall Detection (WiFi CSI)
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange.svg" alt="TensorFlow">
  <img src="https://img.shields.io/badge/ESP32-Ready-green.svg" alt="ESP32">
  <img src="https://img.shields.io/badge/Status-Phase%202%20Complete-brightgreen.svg" alt="Status">
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Quick Start for Team](#-quick-start-for-team)
- [Project Structure](#-project-structure)
- [Setup Instructions](#-setup-instructions)
- [Running the Pipeline](#-running-the-pipeline)
- [Team Workflow](#-team-workflow)
- [Model Details](#-model-details)
- [ESP32 Deployment](#-esp32-deployment)
- [Contributing](#-contributing)

---

## 🎯 Overview

VitaLink is a hackathon-ready medical IoT system that combines:

| Feature | Technology | Use Case |
|---------|------------|----------|
| **Silent Speech Recognition** | Throat EMG + CNN | Patients communicate without speaking |
| **Breathing Rate Detection** | WiFi CSI + LSTM | Monitor respiratory health |
| **Fall Detection** | WiFi CSI + Classification | Alert for patient falls |

### Target Hardware
- **ESP32** microcontroller (320KB RAM, 4MB Flash)
- Optimized for real-time edge inference

---

## 🚀 Quick Start for Team

### 1. Clone the Repository
```bash
git clone https://github.com/rahulkannan08/medical_model.git
cd medical_model/VitaLink
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate Data & Run Pipeline
```bash
# Step 1: Generate synthetic data
python run_preprocessing.py

# Step 2: Train models
python train_models.py
```

### 5. View Results
```bash
jupyter notebook notebooks/
```

---

## 📁 Project Structure

```
VitaLink/
├── 📄 README.md                 # This file
├── 📄 requirements.txt          # Python dependencies
├── 📄 .gitignore               # Git ignore rules
│
├── 📂 data/
│   ├── raw/                    # Raw datasets (not in git)
│   │   ├── emg_kaggle/         # EMG data from Kaggle
│   │   ├── wifi_csi/           # WiFi CSI data
│   │   ├── fall_data/          # Fall detection data
│   │   └── synthetic/          # Generated synthetic data
│   └── processed/              # Preprocessed tensors (not in git)
│       ├── emg/                # EMG numpy arrays
│       └── wifi/               # WiFi CSI numpy arrays
│
├── 📂 notebooks/
│   ├── 01_data_ingestion.ipynb       # Data download & loading
│   ├── 02_emg_preprocessing.ipynb    # EMG signal processing
│   ├── 03_wifi_preprocessing.ipynb   # WiFi CSI processing
│   ├── 04_dataset_validation.ipynb   # Validation & splits
│   └── 05_training_results.ipynb     # Training visualization
│
├── 📂 simulation/
│   └── signal_simulators.py    # EMG/CSI signal generators
│
├── 📂 models/
│   ├── architectures.py        # Neural network definitions
│   ├── training.py             # Training utilities
│   ├── checkpoints/            # Saved model weights (not in git)
│   ├── tflite/                 # TFLite models (not in git)
│   └── reports/                # Training reports (JSON)
│
├── 📂 deployment/
│   └── README.md               # ESP32 deployment guide
│
├── 📂 reports/
│   └── data_summary.md         # Dataset statistics
│
├── 📄 run_preprocessing.py     # Data preprocessing script
└── 📄 train_models.py          # Model training script
```

---

## 🔧 Setup Instructions

### Prerequisites
- Python 3.8 or higher
- pip package manager
- Git
- (Optional) CUDA for GPU training

### Required Packages
```
numpy>=1.21.0
pandas>=1.3.0
scipy>=1.7.0
scikit-learn>=0.24.0
tensorflow>=2.8.0
matplotlib>=3.4.0
jupyter>=1.0.0
```

### GPU Support (Optional)
```bash
pip install tensorflow-gpu
```

### Kaggle API (Optional - for real data)
1. Create account at [kaggle.com](https://kaggle.com)
2. Go to Settings → API → Create New Token
3. Save `kaggle.json` to `~/.kaggle/` (Linux/Mac) or `C:\Users\<username>\.kaggle\` (Windows)

---

## ▶️ Running the Pipeline

### Option A: Full Pipeline (Recommended)
```bash
# 1. Preprocess data
python run_preprocessing.py

# 2. Train models
python train_models.py
```

### Option B: Jupyter Notebooks (Step-by-step)
```bash
jupyter notebook notebooks/
```

Run notebooks in order:
1. `01_data_ingestion.ipynb` - Download/generate data
2. `02_emg_preprocessing.ipynb` - Process EMG signals
3. `03_wifi_preprocessing.ipynb` - Process WiFi CSI
4. `04_dataset_validation.ipynb` - Validate & split
5. `05_training_results.ipynb` - View results

---

## 👥 Team Workflow

### Branch Strategy
```
main                 # Stable, deployable code
├── develop          # Integration branch
├── feature/emg      # EMG model improvements
├── feature/wifi     # WiFi CSI improvements
└── feature/esp32    # ESP32 deployment
```

### Team Assignments

| Role | Responsibility | Key Files |
|------|---------------|-----------|
| **ML Engineer 1** | EMG Model | `02_emg_preprocessing.ipynb`, `architectures.py` |
| **ML Engineer 2** | WiFi CSI Model | `03_wifi_preprocessing.ipynb`, `architectures.py` |
| **Data Engineer** | Data Pipeline | `run_preprocessing.py`, `signal_simulators.py` |
| **Embedded Dev** | ESP32 Code | `deployment/` folder |

### Git Workflow
```bash
# Create feature branch
git checkout -b feature/your-feature

# Make changes and commit
git add .
git commit -m "feat: description of changes"

# Push to remote
git push origin feature/your-feature

# Create Pull Request on GitHub
```

### Commit Convention
```
feat: Add new feature
fix: Bug fix
docs: Documentation update
refactor: Code refactoring
test: Add tests
```

---

## 🧠 Model Details

### EMG Silent Speech Model
| Parameter | Value |
|-----------|-------|
| Architecture | CNN (3 conv layers) |
| Input Shape | (2, 2000) - 2 channels, 2 seconds |
| Output | 6 classes: water, pain, yes, no, nurse, noise |
| Parameters | ~18,000 |
| Size (Int8) | ~18 KB |

### WiFi CSI Multi-Task Model
| Parameter | Value |
|-----------|-------|
| Architecture | CNN-LSTM |
| Input Shape | (50, 10) - 50 timesteps, 10 features |
| Output 1 | 4 classes: normal, rapid, falling, resting |
| Output 2 | BPM regression (12-30) |
| Parameters | ~12,000 |
| Size (Int8) | ~12 KB |

---

## 🔌 ESP32 Deployment

### Phase 3 (Coming Soon)
- TensorFlow Lite Micro integration
- Real-time EMG inference
- WiFi CSI extraction
- Combined VitaLink firmware

### Hardware Requirements
- ESP32 DevKit (ESP32-WROOM-32)
- MyoWare 2.0 or AD8232 EMG sensor
- USB cable for programming

---

## 📊 Current Status

| Phase | Status | Description |
|-------|--------|-------------|
| **Phase 1** | ✅ Complete | Data preprocessing pipeline |
| **Phase 2** | ✅ Complete | Model training |
| **Phase 3** | 🔄 Pending | ESP32 deployment |

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'feat: Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📞 Team Contact

| Name | Role | GitHub |
|------|------|--------|
| Rahul Kannan | Lead | [@rahulkannan08](https://github.com/rahulkannan08) |

---

## 📄 License

This project is for hackathon/educational purposes.

---

<p align="center">
  <strong>Built with ❤️ for Medical IoT Innovation</strong>
</p>
