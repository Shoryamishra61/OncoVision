# OncoVision — Product Requirements Document (PRD)

> **Version**: 1.0  
> **Date**: 2026-05-01  
> **Status**: Draft — Awaiting Review  
> **Owner**: OncoVision Engineering

---

## 1. Executive Summary

OncoVision is a **production-grade deep learning system** for detecting and classifying lung cancer from histopathological CT scan imagery. It leverages a **fine-tuned ResNet-50** backbone with a custom classification head, achieving **≥90% test accuracy** on the LC25000 dataset. The system provides **Grad-CAM explainability**, a **FastAPI inference server**, and a **premium clinical web dashboard** — delivering an end-to-end pipeline from raw data ingestion to actionable diagnostic predictions.

### Key Differentiators

| Capability | Detail |
|---|---|
| **Transfer Learning** | Fine-tuned ResNet-50 (ImageNet) — 35% training time reduction |
| **Class Imbalance Handling** | OpenCV augmentation pipelines + class-weighted loss |
| **Explainability** | Grad-CAM heatmaps for clinical transparency |
| **Production API** | FastAPI with health checks, CORS, structured responses |
| **Clinical UI** | Drag-and-drop dashboard with real-time Grad-CAM overlays |

---

## 2. Problem Statement

### Clinical Context
Lung cancer is the **leading cause of cancer-related deaths worldwide**. Early and accurate classification of lung tissue — distinguishing benign from malignant subtypes — directly impacts treatment planning and patient survival rates. Manual histopathological review is:
- **Time-intensive**: Pathologists spend 10–30 minutes per slide
- **Error-prone**: Inter-observer variability ranges 10–25%
- **Bottlenecked**: Global pathologist shortage (particularly in developing regions)

### Technical Gap
Existing open-source solutions often lack:
- Reproducible training pipelines with proper data splits
- Explainability layers required for clinical trust
- Production-ready inference serving
- End-to-end automation from data download to deployment

**OncoVision bridges this gap** by delivering a fully reproducible, explainable, and deployable lung cancer classifier.

---

## 3. Goals & Success Criteria

### Primary Goals

| # | Goal | Metric | Target |
|---|---|---|---|
| G1 | Classification accuracy | Test accuracy | **≥ 90%** |
| G2 | Per-class performance | Weighted F1-Score | **≥ 0.88** |
| G3 | Discrimination ability | ROC-AUC (macro) | **≥ 0.95** |
| G4 | Training efficiency | Time vs. training from scratch | **35% reduction** |
| G5 | Inference latency | Single image prediction (CPU) | **< 500ms** |
| G6 | Inference latency | Single image prediction (GPU) | **< 100ms** |
| G7 | Explainability | Grad-CAM coverage of tissue regions | **> 80%** of heatmaps highlight tissue, not background |

### Non-Goals (Out of Scope for v1.0)
- Real-time whole-slide image (WSI) analysis
- FDA/CE regulatory submission
- Multi-organ cancer detection
- DICOM/PACS integration
- Federated learning across institutions

---

## 4. Dataset Specification

### LC25000 — Lung and Colon Cancer Histopathological Image Dataset

| Property | Value |
|---|---|
| **Source** | [Kaggle LC25000](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) |
| **Total Images** | 25,000 (5 classes) |
| **Lung-Only Subset** | **15,000 images** (3 classes) |
| **Image Dimensions** | 768 × 768 pixels (JPEG) |
| **Target Resolution** | 224 × 224 (ResNet-50 input) |

### Class Distribution (Lung Subset)

| Class | Label | Count | Split (70/15/15) |
|---|---|---|---|
| Lung Benign Tissue | `lung_n` | 5,000 | 3,500 / 750 / 750 |
| Lung Adenocarcinoma | `lung_aca` | 5,000 | 3,500 / 750 / 750 |
| Lung Squamous Cell Carcinoma | `lung_scc` | 5,000 | 3,500 / 750 / 750 |

> [!NOTE]
> While the base dataset is balanced, the augmentation pipeline is **class-aware** and designed to handle potential imbalance in future datasets or custom subsets.

---

## 5. System Architecture

```mermaid
graph TD
    subgraph Data Pipeline
        A[Kaggle API Download] --> B[Raw Data Extraction]
        B --> C[Lung Class Filtering]
        C --> D[OpenCV Preprocessing]
        D --> E[Stain Normalization]
        E --> F[Stratified Split]
        F --> G[Class-Aware Augmentation]
    end

    subgraph Training Pipeline
        G --> H["tf.data Pipeline + Prefetch"]
        H --> I["Phase 1: Feature Extraction (Frozen ResNet-50)"]
        I --> J["Phase 2: Fine-Tuning (Last 30 Layers)"]
        J --> K[Model Checkpointing]
        K --> L[TensorBoard Logging]
    end

    subgraph Evaluation
        K --> M[Metrics Computation]
        M --> N[Confusion Matrix + ROC/PR Curves]
        K --> O[Grad-CAM Explainability]
        O --> P[Heatmap Generation]
    end

    subgraph Inference
        K --> Q[Model Loading + Warm-up]
        Q --> R[FastAPI Server]
        R --> S["POST /predict"]
        R --> T["POST /predict/explain"]
        R --> U["GET /health"]
    end

    subgraph Web Dashboard
        S --> V[Results Display]
        T --> W[Grad-CAM Overlay]
        V --> X[Premium Clinical UI]
        W --> X
    end
```

---

## 6. Functional Requirements

### FR-1: Data Pipeline

| ID | Requirement | Priority |
|---|---|---|
| FR-1.1 | Auto-download LC25000 via Kaggle API with fallback to manual download instructions | P0 |
| FR-1.2 | Filter and extract lung-only classes into `data/raw/{class_name}/` | P0 |
| FR-1.3 | Resize all images to 224×224 using OpenCV `cv2.resize` with `INTER_AREA` | P0 |
| FR-1.4 | Apply Reinhard stain normalization for color consistency across slides | P1 |
| FR-1.5 | Perform stratified train/val/test split (70/15/15) with fixed random seed | P0 |
| FR-1.6 | Apply ResNet-50 `preprocess_input` normalization | P0 |
| FR-1.7 | Save processed images to `data/processed/{split}/{class}/` | P0 |

### FR-2: Augmentation Pipeline

| ID | Requirement | Priority |
|---|---|---|
| FR-2.1 | Implement `AugmentationPipeline` class with configurable transforms | P0 |
| FR-2.2 | Support: rotation (±15°), horizontal/vertical flip | P0 |
| FR-2.3 | Support: brightness/contrast adjustment (0.8–1.2 range) | P0 |
| FR-2.4 | Support: Gaussian noise injection | P1 |
| FR-2.5 | Support: elastic deformation for tissue morphology variation | P1 |
| FR-2.6 | Support: color jittering (hue/saturation) | P1 |
| FR-2.7 | Class-aware augmentation (heavier on minority classes) | P0 |
| FR-2.8 | Save augmented images to `data/augmented/` | P0 |

### FR-3: Model Architecture

| ID | Requirement | Priority |
|---|---|---|
| FR-3.1 | Load ResNet-50 with ImageNet weights, `include_top=False`, input shape (224,224,3) | P0 |
| FR-3.2 | Custom classification head: GAP → Dense(512)+BN+Dropout(0.4) → Dense(256)+BN+Dropout(0.3) → Dense(3, softmax) | P0 |
| FR-3.3 | Phase 1: Freeze all ResNet-50 base layers | P0 |
| FR-3.4 | Phase 2: Unfreeze last 30 layers for fine-tuning | P0 |
| FR-3.5 | Compile with `categorical_crossentropy` + computed class weights | P0 |
| FR-3.6 | Support mixed-precision training (auto-detect GPU) | P1 |

### FR-4: Training Pipeline

| ID | Requirement | Priority |
|---|---|---|
| FR-4.1 | `OncoVisionTrainer` class orchestrating two-phase training | P0 |
| FR-4.2 | Phase 1: 15 epochs, lr=1e-3, batch_size=32, Adam optimizer | P0 |
| FR-4.3 | Phase 2: 25 epochs, lr=1e-5, batch_size=16, Adam optimizer | P0 |
| FR-4.4 | `tf.data` pipeline with prefetching and caching | P0 |
| FR-4.5 | Automatic class weight computation via `sklearn.utils.class_weight` | P0 |
| FR-4.6 | Callbacks: ModelCheckpoint, EarlyStopping(patience=7), ReduceLROnPlateau(factor=0.5, patience=3), TensorBoard | P0 |
| FR-4.7 | Warmup + Cosine Decay learning rate schedule | P1 |
| FR-4.8 | Custom `MetricsLogger` callback for per-epoch detailed metrics | P1 |
| FR-4.9 | Save training history (JSON) for post-training analysis | P0 |

### FR-5: Evaluation & Explainability

| ID | Requirement | Priority |
|---|---|---|
| FR-5.1 | Compute accuracy, precision, recall, F1 (per-class + weighted average) | P0 |
| FR-5.2 | Generate confusion matrix with seaborn heatmap | P0 |
| FR-5.3 | Compute ROC curves + AUC per class (one-vs-rest) | P0 |
| FR-5.4 | Compute Precision-Recall curves per class | P1 |
| FR-5.5 | Export classification report as JSON + formatted console output | P0 |
| FR-5.6 | `GradCAMExplainer` class targeting `conv5_block3_out` layer | P0 |
| FR-5.7 | Generate heatmap overlay on original image with configurable opacity | P0 |
| FR-5.8 | Batch Grad-CAM for entire test set with saved outputs | P1 |
| FR-5.9 | Save all plots/reports to `results/plots/` and `results/reports/` | P0 |

### FR-6: Inference Server

| ID | Requirement | Priority |
|---|---|---|
| FR-6.1 | `POST /predict` — Accept image upload, return: class, confidence, all probabilities | P0 |
| FR-6.2 | `POST /predict/explain` — Return prediction + base64-encoded Grad-CAM heatmap | P0 |
| FR-6.3 | `GET /health` — Return server status, model loaded flag, uptime | P0 |
| FR-6.4 | `GET /model/info` — Return model metadata (architecture, accuracy, classes, version) | P1 |
| FR-6.5 | CORS enabled (configurable origins) for web dashboard | P0 |
| FR-6.6 | Input validation: file type check (JPEG/PNG), max size (10MB) | P0 |
| FR-6.7 | Structured JSON error responses with appropriate HTTP status codes | P0 |
| FR-6.8 | Request logging with timestamps | P1 |

### FR-7: Web Dashboard

| ID | Requirement | Priority |
|---|---|---|
| FR-7.1 | Dark theme with medical-blue accent palette (#0A192F base) | P0 |
| FR-7.2 | Drag-and-drop upload zone with file picker fallback | P0 |
| FR-7.3 | Results panel: predicted class, confidence bar chart (all 3 classes) | P0 |
| FR-7.4 | Grad-CAM heatmap overlay display alongside original image | P0 |
| FR-7.5 | Model statistics panel: accuracy, F1, AUC metrics | P1 |
| FR-7.6 | Glassmorphism card design, smooth CSS animations | P0 |
| FR-7.7 | Inter/Roboto typography via Google Fonts | P0 |
| FR-7.8 | Responsive layout (desktop + tablet) | P0 |
| FR-7.9 | Loading states and error handling UI | P0 |

### FR-8: CLI Tools

| ID | Requirement | Priority |
|---|---|---|
| FR-8.1 | `python scripts/train.py --config configs/train_config.yaml` | P0 |
| FR-8.2 | `python scripts/evaluate.py --model <path> --data <path>` | P0 |
| FR-8.3 | `python scripts/predict.py --image <path>` with console output | P0 |

---

## 7. Non-Functional Requirements

| ID | Category | Requirement | Target |
|---|---|---|---|
| NFR-1 | **Performance** | Single-image inference latency (CPU) | < 500ms |
| NFR-2 | **Performance** | Single-image inference latency (GPU) | < 100ms |
| NFR-3 | **Performance** | API throughput (concurrent requests) | ≥ 10 req/s |
| NFR-4 | **Scalability** | Support batch inference via API | Batch size ≤ 32 |
| NFR-5 | **Reliability** | API uptime (local deployment) | 99.5% |
| NFR-6 | **Reliability** | Graceful degradation on invalid inputs | Structured error JSON |
| NFR-7 | **Reproducibility** | Fixed random seeds across all operations | `seed=42` |
| NFR-8 | **Reproducibility** | YAML-based configuration (no hardcoded values) | All hyperparams in config |
| NFR-9 | **Observability** | TensorBoard integration for training monitoring | Real-time |
| NFR-10 | **Observability** | Structured logging (Python `logging` module) | INFO level default |
| NFR-11 | **Security** | File type validation on upload endpoints | Whitelist JPEG/PNG |
| NFR-12 | **Security** | Max upload size enforcement | 10MB |
| NFR-13 | **Portability** | Run on CPU or CUDA GPU (auto-detect) | Zero config change |
| NFR-14 | **Code Quality** | Unit test coverage | ≥ 80% on core modules |
| NFR-15 | **Code Quality** | Type hints on all public functions | 100% |

---

## 8. Technical Specifications

### 8.1 Technology Stack

| Layer | Technology | Version |
|---|---|---|
| **ML Framework** | TensorFlow / Keras | ≥ 2.15 |
| **Transfer Learning** | ResNet-50 (ImageNet) | Keras Applications |
| **Image Processing** | OpenCV | ≥ 4.8 |
| **Data Science** | NumPy, Pandas, scikit-learn | Latest stable |
| **Visualization** | Matplotlib, Seaborn | Latest stable |
| **API Server** | FastAPI + Uvicorn | ≥ 0.109 |
| **Web Frontend** | HTML5, CSS3, Vanilla JS | N/A |
| **Config** | PyYAML | ≥ 6.0 |
| **CLI** | argparse (stdlib) | N/A |
| **Testing** | pytest | ≥ 7.0 |

### 8.2 Model Architecture Detail

```
Input (224 × 224 × 3)
    │
    ▼
┌──────────────────────────────┐
│  ResNet-50 (ImageNet weights)│
│  ─ 48 conv layers            │
│  ─ Phase 1: ALL frozen       │
│  ─ Phase 2: Last 30 unfrozen │
└──────────┬───────────────────┘
           │
    GlobalAveragePooling2D
           │
    Dense(512, ReLU) → BatchNorm → Dropout(0.4)
           │
    Dense(256, ReLU) → BatchNorm → Dropout(0.3)
           │
    Dense(3, Softmax)
           │
    ▼
Output: [lung_benign, lung_aca, lung_scc]
```

### 8.3 Training Configuration

```yaml
# Phase 1 — Feature Extraction
phase1:
  epochs: 15
  learning_rate: 1.0e-3
  batch_size: 32
  optimizer: adam
  frozen_layers: all_resnet

# Phase 2 — Fine-Tuning
phase2:
  epochs: 25
  learning_rate: 1.0e-5
  batch_size: 16
  optimizer: adam
  unfrozen_layers: last_30

# Data
data:
  image_size: [224, 224]
  split_ratio: [0.70, 0.15, 0.15]
  random_seed: 42

# Augmentation
augmentation:
  rotation_range: 15
  horizontal_flip: true
  vertical_flip: true
  brightness_range: [0.8, 1.2]
  zoom_range: [0.9, 1.1]
  gaussian_noise_std: 0.02

# Model
model:
  backbone: resnet50
  num_classes: 3
  dropout_rates: [0.4, 0.3]
  class_names: [lung_benign, lung_aca, lung_scc]
```

---

## 9. Project Structure

```
OncoVision/
├── README.md
├── requirements.txt
├── setup.py
├── Makefile
├── .env.example
├── .gitignore
│
├── configs/
│   └── train_config.yaml
│
├── data/                        # gitignored
│   ├── raw/
│   ├── processed/
│   └── augmented/
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py
│   │   ├── preprocess.py
│   │   └── augmentation.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── resnet_classifier.py
│   │   └── callbacks.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   └── lr_scheduler.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── gradcam.py
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── predictor.py
│   │   └── api.py
│   └── utils/
│       ├── __init__.py
│       ├── config.py
│       ├── logger.py
│       └── visualization.py
│
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/                      # gitignored
│   └── checkpoints/
│
├── logs/                        # gitignored
│   └── tensorboard/
│
├── results/
│   ├── plots/
│   └── reports/
│
├── tests/
│   ├── test_augmentation.py
│   ├── test_model.py
│   ├── test_preprocessing.py
│   └── test_api.py
│
├── web/
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
└── notebooks/
    └── eda.ipynb
```

---

## 10. Testing Strategy

### 10.1 Unit Tests

| Test File | Covers | Key Assertions |
|---|---|---|
| `test_preprocessing.py` | `preprocess.py` | Output shape (224,224,3); pixel range [0,1]; split ratios correct |
| `test_augmentation.py` | `augmentation.py` | Output shape preserved; transform count correct; class-aware weighting |
| `test_model.py` | `resnet_classifier.py` | Output shape (batch, 3); layer freeze/unfreeze; parameter counts |
| `test_api.py` | `api.py` | 200 on valid JPEG; 422 on invalid file; correct JSON schema; CORS headers |

### 10.2 Integration Tests

| Scenario | Steps | Expected |
|---|---|---|
| Full pipeline | Download → Preprocess → Augment → Train (1 epoch) → Evaluate | No errors; metrics JSON created |
| API end-to-end | Start server → Upload image → Verify prediction response | Valid JSON with class + confidence |
| Grad-CAM pipeline | Load model → Generate heatmap → Verify overlay | Heatmap image saved, shape matches input |

### 10.3 Validation Criteria

```bash
# Run all tests
python -m pytest tests/ -v --tb=short

# Model smoke test
python -c "from src.models.resnet_classifier import build_resnet50_classifier; \
           m = build_resnet50_classifier(); print(f'Params: {m.count_params():,}')"

# API smoke test
curl -X POST http://localhost:8000/predict -F "file=@test_image.jpeg"
```

---

## 11. Deployment Architecture

### 11.1 Local Development

```bash
# Setup
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Train
python scripts/train.py --config configs/train_config.yaml

# Serve
uvicorn src.inference.api:app --host 0.0.0.0 --port 8000

# Dashboard
open web/index.html  # or serve via python -m http.server 3000 -d web/
```

### 11.2 Docker (Future — P2)

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.inference.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 12. Risk Register

| # | Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|---|
| R1 | GPU unavailable — slow training | Medium | Medium | Mixed precision off; reduce epochs; use Colab as fallback |
| R2 | Kaggle API auth failure | Low | Medium | Manual download script with direct URL fallback |
| R3 | Overfitting on small dataset | High | Low | Dropout, augmentation, early stopping, class weights |
| R4 | Grad-CAM highlights background | Medium | Low | Validate on test set; retarget to earlier conv layer if needed |
| R5 | Stain variation across labs | High | Medium | Reinhard normalization; aggressive color augmentation |
| R6 | Model too large for deployment | Low | Low | ResNet-50 is ~98MB; acceptable for server deployment |

---

## 13. Implementation Phases & Milestones

### Phase 1 — Foundation (Days 1–2)
- [x] Project structure scaffolding
- [ ] `requirements.txt` + `setup.py` + `Makefile`
- [ ] `train_config.yaml` configuration
- [ ] `config.py` + `logger.py` utilities
- [ ] `.gitignore` + `.env.example`

### Phase 2 — Data Pipeline (Days 2–3)
- [ ] `download.py` — Kaggle dataset download + extraction
- [ ] `preprocess.py` — Resize, normalize, stain normalization, stratified split
- [ ] `augmentation.py` — OpenCV augmentation pipeline with class-aware logic

### Phase 3 — Model & Training (Days 3–5)
- [ ] `resnet_classifier.py` — Two-phase ResNet-50 builder
- [ ] `callbacks.py` — Training callbacks suite
- [ ] `trainer.py` — `OncoVisionTrainer` orchestrator
- [ ] `lr_scheduler.py` — Warmup + Cosine Decay
- [ ] `train.py` — CLI training script

### Phase 4 — Evaluation & Explainability (Days 5–6)
- [ ] `metrics.py` — Full evaluation suite
- [ ] `gradcam.py` — `GradCAMExplainer` implementation
- [ ] `visualization.py` — Plot generation utilities
- [ ] `evaluate.py` — CLI evaluation script

### Phase 5 — Inference & API (Days 6–7)
- [ ] `predictor.py` — Inference pipeline
- [ ] `api.py` — FastAPI server with all endpoints
- [ ] `predict.py` — CLI prediction tool

### Phase 6 — Web Dashboard (Days 7–8)
- [ ] `index.html` — Semantic HTML structure
- [ ] `styles.css` — Premium dark theme + glassmorphism
- [ ] `app.js` — API integration + dynamic UI

### Phase 7 — Testing & Polish (Days 8–9)
- [ ] All 4 test files with ≥80% coverage
- [ ] End-to-end pipeline validation
- [ ] `README.md` with full documentation
- [ ] Final code review + cleanup

---

## 14. API Contract

### `POST /predict`

**Request:** `multipart/form-data` with `file` field (JPEG/PNG, ≤10MB)

**Response (200):**
```json
{
  "prediction": "lung_aca",
  "confidence": 0.943,
  "probabilities": {
    "lung_benign": 0.021,
    "lung_aca": 0.943,
    "lung_scc": 0.036
  },
  "inference_time_ms": 127.4
}
```

### `POST /predict/explain`

**Response (200):**
```json
{
  "prediction": "lung_aca",
  "confidence": 0.943,
  "probabilities": { "...": "..." },
  "gradcam_heatmap": "data:image/png;base64,iVBOR...",
  "target_layer": "conv5_block3_out",
  "inference_time_ms": 342.1
}
```

### `GET /health`

**Response (200):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "uptime_seconds": 3600,
  "gpu_available": false
}
```

### `GET /model/info`

**Response (200):**
```json
{
  "model_name": "OncoVision-ResNet50-v1",
  "backbone": "ResNet-50",
  "num_classes": 3,
  "class_names": ["lung_benign", "lung_aca", "lung_scc"],
  "input_shape": [224, 224, 3],
  "test_accuracy": 0.907,
  "total_params": 24612867
}
```

### Error Response (422/400/500):
```json
{
  "error": "invalid_file_type",
  "message": "Only JPEG and PNG files are accepted",
  "status_code": 422
}
```

---

## 15. Acceptance Criteria Summary

> [!IMPORTANT]
> The system is considered **production-ready** when ALL of the following are met:

- [ ] **≥ 90% test accuracy** on held-out LC25000 lung subset
- [ ] **≥ 0.88 weighted F1** across all 3 classes
- [ ] **≥ 0.95 macro ROC-AUC** across all 3 classes
- [ ] All 4 API endpoints return correct responses
- [ ] Grad-CAM heatmaps visually highlight tissue regions (manual review of 20 samples)
- [ ] Web dashboard loads, accepts uploads, displays predictions + Grad-CAM
- [ ] `pytest` passes with ≥ 80% coverage on core modules
- [ ] Full pipeline runs end-to-end: `download → preprocess → augment → train → evaluate → serve`
- [ ] README documents setup, training, and usage instructions

---

## 16. Open Questions

> [!WARNING]
> **Decisions needed before implementation begins:**

1. **Kaggle API Key** — Do you have `~/.kaggle/kaggle.json` configured? If not, should we build a manual download fallback only?
2. **GPU Availability** — Will training run on a local GPU, Google Colab, or CPU-only? This affects batch sizes and epoch counts.
3. **Docker** — Should we include a Dockerfile for containerized deployment in v1.0 or defer to v1.1?
4. **Model Versioning** — Should we integrate MLflow or Weights & Biases for experiment tracking, or keep it file-based?
5. **Deployment Target** — Is local-only deployment sufficient, or do you need cloud deployment configs (AWS/GCP/HuggingFace Spaces)?
