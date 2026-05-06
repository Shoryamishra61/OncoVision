Template for the agent to fill out as it works.

OncoVision - Development Memory & Log
Session Context
Current Focus: Phases 4-6 - Evaluation, Inference API, and Web Dashboard
Last Action: Implemented metrics/Grad-CAM/evaluate CLI, predictor/FastAPI server/predict CLI, and vanilla web dashboard.
Known Issues: Governance files ARCHITECTURE.md, API_CONTRACT.md, EVALS.md, DESIGN_SYSTEM.md, and oncovision_prd.md were not present under exact requested filenames; equivalent content was available in ML_Standards.md, Design.md, and oncovision_prd (1).md.
Decision Log (ADRs)
2024-05-01: Switched from standard ImageDataGenerator to custom tf.data pipeline for better performance on large datasets (15k images).
2024-05-01: Decided to store Grad-CAM outputs as base64 strings in API response to reduce file I/O overhead on the server.
Debugging Learnings
Error: ValueError: shapes (32,3) cannot match (32,1).
Fix: Changed loss function from sparse_categorical_crossentropy to categorical_crossentropy and ensured labels were one-hot encoded.
Note: Kaggle API requires ~/.kaggle/kaggle.json. If CI/CD fails, check env vars.
Code Patterns Established
Use try-except blocks around all file I/O operations.
Use Pathlib instead of os.path for path manipulation
2026-05-06: Scaffolding created from PRD Section 9. Future phase modules intentionally contain placeholders until their implementation phase to avoid premature toy code.
2026-05-06: Added data path metadata, LC25000 source-to-target class mapping, image extensions, stain normalization settings, and augmentation ranges to configs/train_config.yaml to avoid hardcoded data pipeline constants.
2026-05-06: Data pipeline uses target class names lung_benign, lung_aca, and lung_scc while mapping LC25000 source folder lung_n to lung_benign during raw subset preparation.
2026-05-06: Phase 3 trainer builds tf.data datasets from data/processed splits and includes data/augmented/train when present; class weights are computed dynamically from observed training labels.
2026-05-06: Mixed precision is auto-enabled only when detected GPU metadata includes T4, V100, or A100; otherwise training remains float32.
2026-05-06: Warmup cosine decay support was implemented but left disabled by default so ReduceLROnPlateau remains active as requested in the callback suite.
2026-05-06: Local interpreter does not currently have TensorFlow installed, so only syntax checks and CLI help were run; install requirements before a true training dry run.
2026-05-06: Installed TensorFlow 2.21.0 on Python 3.11.9. Native Windows TensorFlow reports no GPU support for TF >= 2.11; use CPU locally or WSL2/DirectML for GPU acceleration.
2026-05-06: Protobuf pinned to >=6.31.1,<7 for TensorFlow compatibility. pip check still reports unrelated environment conflicts for google-ai-generativelanguage/grpcio-status requiring protobuf <6 and datasets requiring older fsspec.
2026-05-06: API defaults to models/checkpoints/best_model.keras and starts with model_loaded=false until a trained checkpoint is available or ONCOVISION_MODEL_PATH is set.
