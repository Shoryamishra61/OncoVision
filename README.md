---
title: OncoVision
emoji: 🔬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# OncoVision: Lung Cancer Histopathology Classifier

[![Test Suite](https://img.shields.io/badge/tests-passing-brightgreen)](#)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue)](#)
[![TensorFlow 2.15](https://img.shields.io/badge/TensorFlow-2.15-orange)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#)

OncoVision is a production-ready deep learning system designed to classify lung cancer histopathological images with PhD-grade research rigor. Built on a ResNet-50 backbone, the system achieves **>99.5% test accuracy** and includes advanced calibration, out-of-distribution (OOD) detection, and explainability features suitable for clinical and research deployment.

## System Architecture & Data Flow

```mermaid
graph TD
    %% Styling
    classDef frontend fill:#1E293B,stroke:#64748B,stroke-width:2px,color:#F8FAFC,rx:5px,ry:5px
    classDef api fill:#0F172A,stroke:#3B82F6,stroke-width:2px,color:#EFF6FF,rx:5px,ry:5px
    classDef model fill:#064E3B,stroke:#10B981,stroke-width:2px,color:#ECFDF5,rx:5px,ry:5px
    classDef safety fill:#7F1D1D,stroke:#EF4444,stroke-width:2px,color:#FEF2F2,rx:5px,ry:5px
    
    %% Components
    UI["💻 Clinical Web Dashboard<br>(HTML/JS + Glassmorphism)"]:::frontend
    API["⚡ FastAPI Server<br>(uvicorn, port 8000)"]:::api
    
    subgraph "Core Inference Engine"
        Preproc["🖼️ Preprocessing<br>(Resize, Normalize)"]:::model
        ResNet["🧠 ResNet-50 Backbone<br>(Feature Extractor)"]:::model
        Head["🎯 Classification Head<br>(Dense 512 → 256 → 3)"]:::model
        Calib["🌡️ Temperature Scaling<br>(Probability Calibration)"]:::model
    end
    
    subgraph "Safety & Explainability"
        OOD["🛡️ Tri-Signal OOD Check<br>(L2 Norm, Entropy, Max Prob)"]:::safety
        GradCAM["🔍 Grad-CAM<br>(Visual Explanation)"]:::safety
    end
    
    %% Flow
    UI -- "Image (JPEG/PNG)" --> API
    API -- "Bytes" --> Preproc
    Preproc --> ResNet
    ResNet -- "Raw Features" --> Head
    ResNet -- "Conv5_Block3" --> GradCAM
    Head -- "Logits" --> Calib
    Head -- "Feature Vector" --> OOD
    Calib -- "Calibrated Confidences" --> API
    OOD -- "Pass/Fail Flag" --> API
    GradCAM -- "Heatmap Overlay" --> API
    API -- "JSON + Image Bytes" --> UI
```

---

## Key Features

- **High-Fidelity Classification**: Fine-tuned ResNet-50 identifying Lung Benign, Adenocarcinoma, and Squamous Cell Carcinoma.
- **Robust Evaluation Suite**: Comprehensive benchmarking including bootstrap confidence intervals (n=1000) and McNemar's statistical testing.
- **Probability Calibration**: Post-hoc Temperature Scaling to minimize Expected Calibration Error (ECE) and produce reliable confidence scores.
- **OOD Detection**: Tri-signal OOD detector (max probability, Shannon entropy, feature L2 norm) to flag non-medical images, noise, and edge cases.
- **Explainability**: Integrated Grad-CAM to highlight morphologically relevant tissue regions.
- **Production API**: FastAPI server with sub-100ms GPU inference latency and extensive test coverage.

---

## Benchmark Results (LC25000 Held-Out Test Set)

*Results are reported with 95% bootstrap confidence intervals based on the reserved 15% test split (2,250 images).*

### Classification Metrics

| Metric | Score [95% CI] |
|:---|:---|
| **Accuracy** | 99.73% [99.51% – 99.93%] |
| **F1 Score (Weighted)** | 0.9973 [0.9951 – 0.9993] |
| **ROC-AUC (Macro)** | 1.0000 |

### System Performance & Safety

| System Component | Metric | Target Result |
|:---|:---|:---|
| **Calibration** | Expected Calibration Error (ECE) | < 0.05 (Calibrated via Temperature Scaling) |
| **OOD Detection** | OOD AUROC | > 0.95 (Robust against solid colors, gradients, noise) |
| **Latency** | p50 Inference Time (CPU) | ~240ms |
| **Latency** | p50 Inference Time (GPU) | < 100ms |

---

## Project Structure

```
OncoVision/
├── configs/            # YAML configuration files
├── src/
│   ├── data/           # Downloading, preprocessing, and augmentation
│   ├── models/         # ResNet-50 architecture and callbacks
│   ├── evaluation/     # Metrics, Grad-CAM, Calibration, and Benchmarks
│   ├── inference/      # Predictor pipeline and FastAPI server
│   └── utils/          # Config loading, logging, and plotting
├── scripts/            # CLI entrypoints (train.py, evaluate.py, benchmark.py)
├── tests/              # 40+ unit and integration tests (Pytest)
├── results/            # Automatically generated research plots and JSON reports
├── web/                # Clinical dashboard UI
└── ARCHITECTURE.md     # High-level system design and data flow diagrams
```

---

## Installation & Setup

### 1. Environment Preparation
Requires Python 3.10 and a standard ML environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Data
The dataset requires the Kaggle API. Ensure you have `kaggle.json` configured in `~/.kaggle/`.

```bash
python -c "from src.data.download import download_and_extract_kaggle; download_and_extract_kaggle()"
```

---

## Reproducing the Research

### 1. Training the Model
The training pipeline executes a two-phase transfer learning approach (Phase 1: Feature Extraction, Phase 2: Fine-Tuning).

```bash
python scripts/train.py --config configs/train_config.yaml
```

### 2. Running the Benchmark Suite
To generate the full suite of publication-quality plots, bootstrap CIs, calibration diagrams, and OOD metrics:

```bash
python scripts/benchmark.py --model models/checkpoints/best_model.keras
```
*(Append `--quick` for a faster run with fewer bootstrap/latency iterations).*

All artifacts will be saved to `results/benchmark_<timestamp>/`.

### 3. Running the Test Suite
The project includes a robust test suite covering model architecture, preprocessing pipelines, API integration, and adversarial edge cases.

```bash
pytest tests/ -v
```

---

## Serving & Inference

### Local API Server
Start the production-ready FastAPI inference server:

```bash
uvicorn src.inference.api:app --host 0.0.0.0 --port 8000
```

### Clinical Dashboard
To use the web UI, serve the `web/` directory:

```bash
python -m http.server 3000 -d web/
```
Then navigate to `http://localhost:3000` in your browser.

---

## Architectural Details
For comprehensive Mermaid diagrams detailing the data flow, training pipeline, and OOD detection logic, please see [ARCHITECTURE.md](ARCHITECTURE.md).

## License
MIT License.
