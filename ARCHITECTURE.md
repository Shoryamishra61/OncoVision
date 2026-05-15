# OncoVision System Architecture

This document describes the architectural components, data pipelines, and research-grade evaluation suites of the OncoVision lung cancer histopathology classification system. 

## 1. High-Level Data Flow

```mermaid
graph TD
    subgraph Data Acquisition & Preprocessing
        A[LC25000 Kaggle Dataset] --> B[Lung Subset Extraction]
        B --> C[Stratified Split 70/15/15]
        C --> D[Reinhard Stain Normalization]
        D --> E[OpenCV Resize 224x224]
    end

    subgraph Augmentation Pipeline
        E --> F[Class-Aware Augmentation]
        F --> G1[Rotation ±15°]
        F --> G2[Horizontal/Vertical Flip]
        F --> G3[Brightness/Contrast Adjustment]
        F --> G4[Gaussian Noise & Elastic Deform]
    end

    subgraph tf.data Input Pipeline
        G1 & G2 & G3 & G4 --> H[tf.data.Dataset]
        H --> I[ResNet-50 Preprocess]
        I --> J[Prefetch & Cache]
    end
```

## 2. Model Architecture

OncoVision employs a transfer-learning approach using a ResNet-50 backbone pre-trained on ImageNet. A custom classification head is appended, and training proceeds in two phases to prevent catastrophic forgetting.

```mermaid
graph TD
    Input[Input Image 224x224x3] --> ResNet[ResNet-50 Backbone]
    ResNet --> GAP[GlobalAveragePooling2D]
    GAP --> Dense1[Dense 512 + ReLU]
    Dense1 --> BN1[BatchNormalization]
    BN1 --> Drop1[Dropout 0.4]
    Drop1 --> Dense2[Dense 256 + ReLU]
    Dense2 --> BN2[BatchNormalization]
    BN2 --> Drop2[Dropout 0.3]
    Drop2 --> Out[Dense 3 + Softmax]
    
    subgraph Phase 1: Feature Extraction
        ResNet -.->|Frozen| ResNet
        GAP -.->|Trainable| Out
    end
    
    subgraph Phase 2: Fine-Tuning
        ResNet -.->|Unfreeze Last 30 Layers| ResNet
    end
```

## 3. OOD Detection Pipeline

The Out-Of-Distribution (OOD) detection module operates in parallel with the standard classification pipeline. It ensures that the system fails safely when presented with non-medical images, adversarial noise, or extreme edge cases.

```mermaid
graph TD
    Input[Input Image] --> Preprocess[Preprocess & Resize]
    Preprocess --> Model[OncoVision Model]
    
    Model --> Probs[Softmax Probabilities]
    Model --> Features[GAP Feature Vector L2 Norm]
    
    Probs --> MaxProb[Max Probability]
    Probs --> Entropy[Shannon Entropy]
    
    MaxProb --> Check1{Max Prob < 0.90?}
    Entropy --> Check2{Entropy > 0.5?}
    Features --> Check3{Norm < 20 or > 48?}
    
    Check1 -- Yes --> OOD[Flag as OOD]
    Check2 -- Yes --> OOD
    Check3 -- Yes --> OOD
    
    Check1 -- No --> ID[In-Distribution]
    Check2 -- No --> ID
    Check3 -- No --> ID
```

## 4. Calibration & Evaluation Suite

To ensure clinical reliability, the model undergoes post-hoc probability calibration using Temperature Scaling. The benchmark suite generates comprehensive statistics with bootstrap confidence intervals.

```mermaid
graph TD
    subgraph Calibration
        A[Validation Set] --> B[Extract Pre-Softmax Logits]
        B --> C[Minimize NLL via SciPy]
        C --> D[Optimal Temperature T]
        D --> E[Temperature-Scaled Softmax]
    end

    subgraph Benchmarking
        F[Test Set] --> G[Bootstrap Resampling n=1000]
        G --> H1[Mean Accuracy & 95% CI]
        G --> H2[Mean F1 & 95% CI]
        G --> H3[ROC-AUC & 95% CI]
        
        E --> I[Reliability Diagrams]
        E --> J[Expected Calibration Error ECE]
    end
```

## 5. API & Inference Server

The inference pipeline is exposed via a high-performance FastAPI server designed for local or containerized deployment for faster access.

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Preprocessor
    participant Predictor
    participant Explainer
    
    Client->>API: POST /predict/explain (Image Bytes)
    API->>Preprocessor: Decode & Resize
    Preprocessor-->>API: Array (224, 224, 3)
    API->>Predictor: Model Forward Pass
    Predictor-->>API: Probabilities & OOD Status
    API->>Explainer: Generate Grad-CAM Heatmap
    Explainer-->>API: Base64 Encoded Image
    API-->>Client: JSON Response
```
