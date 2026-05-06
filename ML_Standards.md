OncoVision - ML Research & Engineering Standards
1. Experimentation & Reproducibility
Context Management
Determinism: All random operations must be seeded.
Environment: Log the GPU type (if available), CUDA version, and TensorFlow version at the start of every training run.
Artifact Versioning: Do not overwrite checkpoints. Use timestamps or version numbers (e.g., model_v1_20240501.h5).
Training Discipline
Overfitting Watch: If val_loss > train_loss by a margin of > 0.1 for 3 consecutive epochs, halt and suggest increased dropout or L2 regularization.
Gradient Explosion/Vanishing: If loss becomes NaN, immediately check learning rate and gradient clipping.
Mixed Precision: Automatically detect GPU support. If NVIDIA T4/V100/A100 is present, enable tf.keras.mixed_precision.set_global_policy('mixed_float16').
2. Data Pipeline Hygiene
Leakage Prevention: Strictly separate Data Augmentation (Training only) from Preprocessing (Train/Val/Test).
Normalization: Apply ResNet-specific preprocessing (tf.keras.applications.resnet50.preprocess_input) after augmentation.
Class Imbalance: Even if the dataset looks balanced, compute class weights dynamically using sklearn.utils.class_weight.compute_class_weight and pass them to model.fit().
3. Evaluation Protocol
Metrics Hierarchy: Accuracy is the vanity metric. F1-Score (Weighted) and ROC-AUC (Macro) are the truth metrics.
Confusion Matrix: Always generate a normalized confusion matrix for the test set.
Explainability Verification: Grad-CAM heatmaps must not focus on image borders. If the heatmap background is > 20% activated, the explainability layer has failed.
4. Code Context & Memory
Docstrings: Use Google Style docstrings for every class and function.
def load_data(path: str) -> Tuple[np.ndarray, np.ndarray]:    """Loads images from directory.    Args:        path: Absolute path to image directory.    Returns:        Tuple of (images, labels)    """
State Tracking: When modifying a model architecture, log the reason (e.g., "Increased dense units to 512 to capture higher-order features") in MEMORY.md.
5. Performance Targets (Hard Stops)
Do not mark a task "Done" unless the PRD targets are met:

Accuracy: ≥ 90%
Inference (CPU): < 500ms
Inference (GPU): < 100ms

---

### 3. `ARCHITECTURE.md` (System Design)
Ensures the full-scale architecture is maintained and not "slopped" together.

```markdown
# OncoVision - System Architecture

## Design Philosophy
We follow a **Layered Architecture** with clear separation between Data, Model, and Serving.
- **Parsimony**: Do not add dependencies unless absolutely necessary.
- **Deep Modules**: Each module (`src/data`, `src/models`) should have a simple public interface and hide internal complexity.

## Directory Structure (Immutable)
```text
src/
├── data/           # Handles ingestion, cleaning, augmentation
├── models/         # Architecture definition, checkpoints
├── training/       # Trainer logic, callbacks, schedulers
├── evaluation/     # Metrics, Grad-CAM, plotting
├── inference/      # Predictor class, API server
└── utils/          # Logging, config loading, helpers
text


---

### 3. `ARCHITECTURE.md` (System Design)
Ensures the full-scale architecture is maintained and not "slopped" together.

```markdown
# OncoVision - System Architecture

## Design Philosophy
We follow a **Layered Architecture** with clear separation between Data, Model, and Serving.
- **Parsimony**: Do not add dependencies unless absolutely necessary.
- **Deep Modules**: Each module (`src/data`, `src/models`) should have a simple public interface and hide internal complexity.

## Directory Structure (Immutable)
```text
src/
├── data/           # Handles ingestion, cleaning, augmentation
├── models/         # Architecture definition, checkpoints
├── training/       # Trainer logic, callbacks, schedulers
├── evaluation/     # Metrics, Grad-CAM, plotting
├── inference/      # Predictor class, API server
└── utils/          # Logging, config loading, helpers
Key Interactions
Data Flow:
Raw Disk -> Ingestion -> Augmentation -> tf.data.Dataset -> Model
Training Flow:
Trainer reads config.yaml -> Builds Model -> Instantiates Callbacks -> Executes fit() -> Saves Checkpoint to models/
Inference Flow:
API receives Request -> Predictor loads Checkpoint -> Preprocesses -> Predicts -> Returns JSON
Dependency Constraints
src/data must not depend on src.models.
src/inference must not depend on src.training.
web/ is static and interacts strictly via REST API (src/inference/api).
text


---

### 4. `API_CONTRACT.md` (Strict Interface)
Derived from the PRD to ensure the API and Frontend match perfectly.

```markdown
# OncoVision - API Contract & Schema

## Base URL
`http://localhost:8000`

## Endpoints

### 1. Health Check
`GET /health`
- **Response**: `{"status": "healthy", "model_loaded": true, "gpu_available": bool}`

### 2. Predict
`POST /predict`
- **Content-Type**: `multipart/form-data`
- **Body**: `file` (JPEG/PNG, max 10MB)
- **Success (200)**:
  ```json
  {
    "prediction": "lung_aca",
    "confidence": 0.94,
    "probabilities": { "lung_benign": 0.02, "lung_aca": 0.94, "lung_scc": 0.04 },
    "inference_time_ms": 120.5
  }
---

### 4. `API_CONTRACT.md` (Strict Interface)
Derived from the PRD to ensure the API and Frontend match perfectly.

```markdown
# OncoVision - API Contract & Schema

## Base URL
`http://localhost:8000`

## Endpoints

### 1. Health Check
`GET /health`
- **Response**: `{"status": "healthy", "model_loaded": true, "gpu_available": bool}`

### 2. Predict
`POST /predict`
- **Content-Type**: `multipart/form-data`
- **Body**: `file` (JPEG/PNG, max 10MB)
- **Success (200)**:
  ```json
  {
    "prediction": "lung_aca",
    "confidence": 0.94,
    "probabilities": { "lung_benign": 0.02, "lung_aca": 0.94, "lung_scc": 0.04 },
    "inference_time_ms": 120.5
  }
Error (422): {"error": "invalid_file_type", "message": "..."}
3. Explain
POST /predict/explain

Body: Same as /predict
Success (200): Extends /predict with:
json

{
  "gradcam_heatmap": "data:image/png;base64,...",
  "target_layer": "conv5_block3_out"
}
Integration Rules
The Web Dashboard (web/app.js) must strictly consume these endpoints.
If the API response key changes, update web/app.js immediately to prevent runtime errors.
text


---

### 5. `EVALS.md` (Evaluation Metrics)
Directs the agent on how to measure success.
---

### 5. `EVALS.md` (Evaluation Metrics)
Directs the agent on how to measure success.

```markdown
# OncoVision - Evaluation & Success Metrics

## Success Definition
The model is "Production Ready" only when **ALL** of the following criteria are satisfied on the Test Set:

### Primary Metrics (Hard Gates)
1.  **Accuracy**: Must be ≥ 0.90.
2.  **F1-Score (Weighted)**: Must be ≥ 0.88.
3.  **ROC-AUC (Macro)**: Must be ≥ 0.95.

### Secondary Metrics (Quality Checks)
4.  **Confusion Matrix**: Diagonal dominance. No single class should have > 15% misclassification rate.
5.  **Inference Latency**:
    - CPU: < 500ms per image.
    - GPU: < 100ms per image.

### Explainability Checks
6.  **Grad-CAM Localization**: Manually verify 20 random samples. The heatmap overlay must cover the tissue region, not the background black pixels.

## Failure Modes
- **If Accuracy < 85%**: Check data leakage, verify labels, and consider unfreezing more backbone layers.
- **If Val Loss Oscillates**: Lower learning rate or increase batch size.
- **If Overfitting (Train Acc >> Val Acc)**: Increase dropout rates or augmentation intensity.

```markdown
# OncoVision - Evaluation & Success Metrics

## Success Definition
The model is "Production Ready" only when **ALL** of the following criteria are satisfied on the Test Set:

### Primary 