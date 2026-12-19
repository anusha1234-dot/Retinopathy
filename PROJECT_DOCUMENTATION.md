# Diabetic Retinopathy Detection — Complete Implementation & Level 4 Future Work Documentation

**Project:** Lightweight Automated Diabetic Retinopathy (DR) Screening, Explainability & Controlled Continual Learning  
**Dataset:** APTOS 2019 Blindness Detection (`2,930` labeled retinal fundus images, ICDR Grades `0–4`)  
**Core Model:** Custom 4-Block CNN (`DR_Custom_CNN`, fixed at `423,397` parameters)  

---

## 1. Executive Summary & 4-Level Implementation Maturity

This project delivers an end-to-end, CPU-friendly, explainable deep learning system for grading retinal fundus photographs into the five **International Clinical Diabetic Retinopathy (ICDR)** severity stages (`0: No DR` through `4: Proliferative DR`).

Rather than scaling up to multi-million-parameter transfer-learning backbones, the implemented work focuses on maximizing unseen-image generalization, clinical interpretability, and safe continual learning while keeping the custom CNN architecture fixed at **`423,397` parameters**.

The project maps naturally onto a **4-Level Implementation Maturity Framework**, where **Levels 1–3 are implemented** in this repository and **Level 4 defines the Future Work roadmap**:

| Level | Stage Name | Status | Core Capabilities & Key Artifacts |
| :--- | :--- | :--- | :--- |
| **Level 1** | **Baseline Prototype** | **Implemented** | EDA (`eda.py`), initial `224×224` CLAHE pipeline, custom 4-block CNN (`model.py`), Colab GPU script (`DR_Colab_Train.ipynb`), baseline `cnn_v1.h5` checkpoint. |
| **Level 2** | **Leak-Free Adaptive & Explainable Pipeline** | **Implemented** | Clean stratified `70/10/20` split, auto-crop black borders + LAB CLAHE (`preprocess.py`), domain-randomization augmentation, Focal Loss + sqrt-smoothed class weights + `ReduceLROnPlateau` (`train.py` → `cnn_v2.h5`), 4-view TTA (`evaluate.py`), Grad-CAM + Streamlit UI (`app.py`). |
| **Level 3** | **Controlled Continual Learning & Safety Gating** | **Implemented** | Expert-only verified feedback loop (`data/verified_new/`), 300-image stratified Experience Replay buffer (`replay_buffer.csv`), optional Elastic Weight Consolidation (`--ewc`), candidate checkpointing, and validation promotion gate (`adapt.py`). |
| **Level 4** | **Clinical Reliability, Rare-Class Recovery & Production Deployment** | **Future Work** | Fixing Grade 4/Grade 1 recall collapse, formal multi-clinic `E5`/`E6` continual learning benchmarks, image quality & OOD gating, uncertainty calibration, and production clinical API/FHIR integration. |

---

## 2. Complete Repository & Artifact Inventory

### 2.1 Code & Documentation Files
| File | Phase / Role | Description |
| :--- | :--- | :--- |
| [eda.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/eda.py) | Phase 1 — EDA | Loads `data/train.csv`, checks missing values and image counts, prints grade breakdown, and saves `saved_model/grade_distribution.png`. |
| [preprocess.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/preprocess.py) | Phase 2 — Preprocessing | Implements `crop_black_borders()`, `apply_clahe()`, `preprocess_array()`, `preprocess_image()`, and generates `saved_model/preprocessing_before_after.png`. |
| [model.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/model.py) | Phase 3 — Architecture | Defines `DR_Custom_CNN` (`4` Conv blocks + GAP + Dense head = `423,397` parameters). |
| [train.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/train.py) | Phase 4 — Adaptive Training | Performs leak-free `70/10/20` stratified split, builds `replay_buffer.csv`, applies domain augmentation, Focal Loss, sqrt class weights, and `ReduceLROnPlateau`, saving `cnn_v2.h5` and `dr_cnn.h5`. |
| [evaluate.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/evaluate.py) | Phase 5 — Evaluation | Evaluates checkpoints on the unseen `20%` test set (`586` images) with optional `--tta` and logs metrics/plots to `saved_model/`. |
| [app.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/app.py) | Phase 6 — Web Application | Dual-tab Streamlit screening UI with auto-crop + CLAHE visualization, 4-view TTA toggle, Grad-CAM (`relu_4`) overlay, results dashboard, and verified-label saving. |
| [adapt.py](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/adapt.py) | Phase 7/8 — Continual Learning | Fine-tunes candidate checkpoints on `data/verified_new/` + `replay_buffer.csv` with optional EWC (`--ewc`) and enforces a validation promotion gate before updating `dr_cnn.h5`. |
| [DR_Colab_Train.ipynb](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/DR_Colab_Train.ipynb) | Cloud Training Backup | Google Colab T4 GPU notebook for baseline training (`cnn_v1` style `80/20` categorical cross-entropy workflow). |
| [README.md](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/README.md) | Project Overview | Setup instructions, Kaggle APTOS 2019 download guide, and step-by-step CLI commands. |
| [VIVA_GUIDE.md](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/VIVA_GUIDE.md) | Presentation Guide | 5-slide presentation outline, layer-by-layer CNN summary, and viva Q&A. |
| [DR_Workflow.pdf](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/DR_Workflow.pdf) | Visual Workflow Summary | 4-page summary report covering phases, architecture, results, and continual adaptation. |
| [DR_Demo_Research_Paper.pdf](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/DR_Demo_Research_Paper.pdf) | Academic Draft | 3-page research manuscript draft documenting E1 → E2 → E2+TTA ablations and continual learning design. |
| [requirements.txt](file:///c:/Users/ANUSHA/OneDrive/Desktop/dr/requirements.txt) | Dependencies | Python dependencies (`tensorflow>=2.15.0`, `opencv-python-headless`, `scikit-learn`, `matplotlib`, `streamlit`, `pandas`, `numpy`, `pillow`). |

### 2.2 Saved Models, Splits, Data & Visual Artifacts
- **Trained Checkpoints (`saved_model/`):**
  - `saved_model/dr_cnn.h5` — Active promoted model (currently matches `cnn_v2.h5`).
  - `saved_model/versions/cnn_v1.h5` — Level 1 baseline model (`cnn_v1_metrics.json`: `test_accuracy = 0.7201`, `qwk = 0.6994` from the initial uncropped/leaked split).
  - `saved_model/versions/cnn_v2.h5` — Level 2 adaptive model (`70/10/20` leak-free split).
- **Reproducible Dataset Splits & Replay Buffer (`saved_model/`):**
  - `train_split.csv` (`2,051` rows), `val_split.csv` (`293` rows), `test_split.csv` (`586` rows), `replay_buffer.csv` (`300` rows).
- **Metrics & Plots (`saved_model/`):**
  - `metrics.json`, `experiments.json`, `history.json`.
  - `grade_distribution.png`, `preprocessing_before_after.png`, `training_curves.png`, `confusion_matrix.png`.
- **Benchmark Samples (`samples/`):**
  - `grade_0_no_dr.png`, `grade_1_mild_npdr.png`, `grade_2_moderate_npdr.png`, `grade_3_severe_npdr.png`, `grade_4_proliferative_dr.png`.

---

## 3. Detailed Technical Documentation of What Was Implemented (Levels 1–3)

### 3.1 Dataset & Leak-Free Stratified Partitioning (`eda.py`, `train.py`)
The project uses **`2,930`** labeled retinal fundus photographs from `data/train.csv` and `data/train_images/`. Because severe DR grades are strongly underrepresented (Grade 0 is `48.9%` vs. Grade 3 at `5.3%`), all partitions use `stratify=diagnosis` with `random_state=42`.

In **Level 1**, the baseline split (`80/20` in `DR_Colab_Train.ipynb`) used the `20%` test set as `validation_data` during training, introducing **checkpoint leakage** into `ModelCheckpoint`. In **Level 2 (`train.py`)**, this was corrected into a strict **`70%` Train / `10%` Validation / `20%` Unseen Test** split (`test_size=0.20`, then `test_size=0.125` on the remaining `80%`), plus a balanced **Experience Replay buffer** (`60` images per grade sampled from `train_df`):

| Grade | ICDR Severity Label | Full Dataset | Train (`70%`) | Val (`10%`) | Test (`20%`) | Replay Buffer |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | No DR | `1,434` (`48.9%`) | `1,004` | `143` | `287` | `60` |
| **1** | Mild NPDR | `300` (`10.2%`) | `210` | `30` | `60` | `60` |
| **2** | Moderate NPDR | `808` (`27.6%`) | `566` | `81` | `161` | `60` |
| **3** | Severe NPDR | `154` (`5.3%`) | `108` | `15` | `31` | `60` |
| **4** | Proliferative DR | `234` (`8.0%`) | `163` | `24` | `47` | `60` |
| **All** | **Total Images** | **`2,930`** | **`2,051`** | **`293`** | **`586`** | **`300`** |

### 3.2 Domain-Robust Preprocessing Pipeline (`preprocess.py`)
Every image passes through an identical deterministic preprocessing pipeline before entering the CNN:
1. **Color Space Conversion:** `cv2.imread()` BGR → RGB (`preprocess_image()`).
2. **Automatic Black-Border Cropping (`crop_black_borders(tol=7)`):** Converts RGB to grayscale, locates all rows/columns with intensity `> 7`, and crops the tightest bounding box around the circular retinal disc (with an all-black fallback). This prevents external cameras with wide black sidebars from shrinking the effective retinal diameter.
3. **Resizing:** Scales the cropped fundus to `224 × 224 × 3`.
4. **LAB-Space CLAHE (`apply_clahe`):** Converts RGB → LAB and applies Contrast Limited Adaptive Histogram Equalization (`clipLimit=2.0`, `tileGridSize=(8, 8)`) **only on the `L` (lightness) channel**, leaving `A` and `B` color channels untouched so red hemorrhages and yellow exudates retain true color.
5. **Normalization (`preprocess_array`):** Converts `uint8` `[0, 255]` → `float32` `[0.0, 1.0]` via `/ 255.0`. (Training caches preprocessed images as `uint8` in RAM to cut memory usage by 4× and normalizes on-the-fly per batch in `DRDataGenerator`).

### 3.3 Custom 4-Block CNN Architecture (`model.py`)
The `DR_Custom_CNN` model is built from scratch in Keras using `use_bias=False` on convolutions followed by `BatchNormalization`, `ReLU`, and `MaxPooling2D(2×2)`. Using `GlobalAveragePooling2D` instead of `Flatten()` avoids a `50,176`-feature dense explosion (~6.4M params) and locks the architecture at **`423,397` total parameters**:

| Stage | Layer Configuration | Output Shape | Parameters |
| :--- | :--- | :---: | :---: |
| **Input** | `Input(shape=(224, 224, 3))` | `224 × 224 × 3` | `0` |
| **Block 1** | `Conv2D(32, 3×3, same, no bias) → BN → ReLU → MaxPool(2×2)` | `112 × 112 × 32` | `992` |
| **Block 2** | `Conv2D(64, 3×3, same, no bias) → BN → ReLU → MaxPool(2×2)` | `56 × 56 × 64` | `18,688` |
| **Block 3** | `Conv2D(128, 3×3, same, no bias) → BN → ReLU → MaxPool(2×2)` | `28 × 28 × 128` | `74,240` |
| **Block 4** | `Conv2D(256, 3×3, same, no bias) → BN → ReLU (relu_4*) → MaxPool(2×2)` | `14 × 14 × 256` | `295,936` |
| **Head** | `GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.5) → Dense(5, softmax)` | `5` | `33,541` |
| **Total** | **Trainable: `422,437` \| Non-trainable (BN): `960`** | **Grades `0–4`** | **`423,397`** |

*\*Note: Layer `relu_4` (`28 × 28 × 256`, before `pool_4`) is the target layer extracted for Grad-CAM attention heatmaps.*

### 3.4 Zero-Parameter Adaptive Training Upgrades (`train.py`)
To improve generalization without adding a single parameter, `train.py` combines four adaptive techniques exclusively on the `70%` training set (`2,051` images):

1. **Domain-Randomization Augmentation (`augment_image`):**
   - Horizontal flip (`p = 0.5`) and vertical flip (`p = 0.5`).
   - Random rotation in `[-20°, +20°]` and zoom scale in `[0.9, 1.1]` using `BORDER_REFLECT_101` to avoid sharp black corners.
   - Contrast scaling (`[0.85, 1.15]`) and brightness shift (`[-12, +12]`) to simulate cross-camera exposure differences.
2. **Adaptive Focal Loss with Label Smoothing (`make_focal_loss`):**
   - Uses `gamma = 2.0` and `label_smoothing = 0.05` over one-hot targets (`y_smooth = y_true * 0.95 + 0.01`), down-weighting easy well-classified Grade 0 images via `(1 - p)^2` so gradient updates focus on hard misclassified examples.
3. **Sqrt-Smoothed Class Weights:**
   - Computes balanced weights on `y_train` and applies `sqrt(w)` (`{0: 0.64, 1: 1.40, 2: 0.85, 3: 1.95, 4: 1.59}`), softening the ~10:1 raw ratio between Grade 0 and Grade 3 to reduce training loss spikes.
4. **Adaptive Optimization & Leak-Free Callbacks:**
   - Optimizer: `Adam(learning_rate=0.001)`, `batch_size=32`, `epochs=30`.
   - `ModelCheckpoint`: Saves lowest `val_loss` on the `10%` validation split (`val_split.csv`).
   - `ReduceLROnPlateau`: Halves LR (`factor=0.5`, `patience=3`, `min_lr=1e-5`) when `val_loss` stalls.
   - `EarlyStopping`: Patience `7` epochs with `restore_best_weights=True`.
   - **Observed Training Run (`saved_model/history.json`):** Ran `30` epochs; minimum `val_loss = 0.4752` occurred at **Epoch 27** (`val_accuracy = 73.72%` peaked at Epoch 22), while LR stepped down from `0.001` → `0.0005` → `0.00025` → `0.000125`.

### 3.5 Evaluation, 4-View TTA & Ablation Results (`evaluate.py`, `saved_model/experiments.json`)
`evaluate.py` benchmarks models on the strictly held-out `586`-image test set (`saved_model/test_split.csv`) and supports **4-view Test-Time Augmentation (`--tta`)**, averaging softmax probabilities across:
1. Original preprocessed image
2. Horizontal flip (`x[:, :, ::-1, :]`)
3. `+10°` rotation (`BORDER_REFLECT_101`)
4. `-10°` rotation (`BORDER_REFLECT_101`)

#### Overall Test Set Comparison (`n = 586` Unseen Images)
| Experiment Tag | Model & Setup | Accuracy | Balanced Acc | QWK | Macro F1 | Weighted F1 | ROC-AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *(Legacy v1 log)* | `cnn_v1.h5` (`cnn_v1_metrics.json`, pre-crop/leaked split) | `72.01%` | — | `0.6994` | — | — | — |
| `E1_baseline` | `cnn_v1.h5` + auto-crop, TTA OFF | `67.92%` | `44.58%` | `0.6327` | `0.4357` | `0.6500` | `0.8583` |
| `E2_adaptive` | `cnn_v2.h5` (70/10/20, Focal, Aug, LR), TTA OFF | `72.35%` | `45.76%` | `0.7242` | `0.4528` | `0.6850` | `0.8683` |
| `E2_adaptive_tta` | `cnn_v2.h5` + **4-View TTA ON** | **`72.70%`** | `45.70%` | **`0.7475`** | `0.4521` | `0.6830` | **`0.8683`** |

#### Per-Grade Sensitivity & Specificity (`saved_model/experiments.json`)
| DR Grade | `E1_baseline` (Sens. / Spec.) | `E2_adaptive` (Sens. / Spec.) | `E2_adaptive_tta` (Sens. / Spec.) |
| :--- | :---: | :---: | :---: |
| **0 — No DR** (`287`) | `96.52%` / `78.60%` | `95.47%` / `90.30%` | `94.77%` / `92.31%` |
| **1 — Mild** (`60`) | `58.33%` / `85.93%` | `26.67%` / `95.44%` | `15.00%` / `97.34%` |
| **2 — Moderate** (`161`) | `47.83%` / `89.65%` | `77.64%` / `76.47%` | `83.23%` / `72.47%` |
| **3 — Severe** (`31`) | `3.23%` / `99.28%` | `29.03%` / `98.38%` | `35.48%` / `98.92%` |
| **4 — Proliferative** (`47`) | `17.02%` / `99.63%` | `0.00%` / `100.00%` | `0.00%` / `100.00%` |

#### Key Measured Findings & Known Limitations
- **Strengths:** Moving from `E1_baseline` to `E2_adaptive_tta` boosted QWK by **`+0.1148`** (`0.6327` → `0.7475`), accuracy by **`+4.78%`** (`67.92%` → `72.70%`), Grade 0 specificity from `78.60%` → `92.31%`, Grade 2 sensitivity from `47.83%` → `83.23%`, and Grade 3 sensitivity >10× (`3.23%` → `35.48%`).
- **Observed Limitation 1 — Grade 4 & Grade 1 Recall:** Under sqrt-smoothed class weights and `224×224` resolution, `cnn_v2` collapsed **Grade 4 (`47` test images) to `0.0%` sensitivity** (shifted into Grades 2–3), and **Grade 1 sensitivity dropped to `15.0%`** under TTA.
- **Observed Limitation 2 — Continual Learning Benchmark Pending:** `adapt.py` is implemented and structurally verified, but `data/verified_new/` has not yet been populated with external multi-clinic data, so `E5_continual_replay` and `E6_continual_ewc` entries are not yet recorded in `experiments.json`.

### 3.6 Interactive Screening UI & Grad-CAM Explainability (`app.py`)
The Streamlit web application provides two tabs and a pipeline summary sidebar:
- **Tab 1 — Live Screening & Grad-CAM:**
  - Accepts image uploads (`.png`, `.jpg`, `.jpeg`) or `samples/` selection.
  - Controls for **Heatmap Opacity** (`0.2–0.7`, default `0.4`) and **Use TTA (4-view)** (default `ON`).
  - Displays a color-coded ICDR diagnosis banner (`Grade 0–4`, confidence %, clinical urgency badge, and screening note).
  - Shows a 3-panel visual comparison: **1. Original (`224×224`)**, **2. CLAHE Preprocessed**, and **3. Grad-CAM Overlay** (`COLORMAP_JET` computed from gradients w.r.t. `relu_4`), plus an expander for the raw heatmap.
  - Displays color-coded confidence bars across all 5 grades.
  - Includes **Save Verified Label for Continual Learning**, which writes raw RGB images to `data/verified_new/images/` and appends `(filename, diagnosis, verified_at)` to `data/verified_new/labels.csv` only after explicit user/specialist selection.
- **Tab 2 — Model Results & Charts:**
  - Displays `metrics.json` KPIs, the `experiments.json` comparison table, and saved plots (`confusion_matrix.png`, `training_curves.png`, `grade_distribution.png`, `preprocessing_before_after.png`).

### 3.7 Controlled Continual Learning & Safety Gating (`adapt.py`)
`adapt.py` allows safe model adaptation to new clinical domains without catastrophic forgetting:
1. **Human-Verified Input Only:** Reads `data/verified_new/labels.csv` (never auto-labeled predictions, preventing confirmation bias).
2. **Experience Replay Mixing:** Combines verified new images with the `300`-image stratified `saved_model/replay_buffer.csv` (`60` images per grade).
3. **Optional Elastic Weight Consolidation (`--ewc`):** Estimates diagonal Fisher information $F_i = \mathbb{E}[g_i^2]$ on the replay buffer and adds a quadratic regularization penalty (`ewc_lambda = 50.0` default):
   $$L_{\text{total}} = L_{\text{focal}} + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_i^*)^2$$
4. **Low-LR Candidate Fine-Tuning:** Fine-tunes with `lr = 1e-4` (10× smaller than initial training) for `8` epochs (`batch_size = 16`) with domain augmentation, saving to `saved_model/versions/candidate_<timestamp>.h5`.
5. **Validation Promotion Gate:** Compares active `dr_cnn.h5` vs. candidate on `val_split.csv`. Promotes to `saved_model/versions/cnn_v{k}.h5` and overwrites `dr_cnn.h5` **only if** `cand_qwk >= curr_qwk` and `cand_acc >= curr_acc - 0.01`; otherwise rejects the candidate and keeps the active model untouched. If promoted, evaluates on `test_split.csv` with TTA and logs `E5_continual_replay` or `E6_continual_ewc` to `experiments.json`.

---

## 4. Level 4 Implementation — Future Work Roadmap

To advance this system from a **Level 3 research screening prototype** to a **Level 4 clinically robust, calibrated, and production-ready platform**, future work is organized into four concrete implementation tracks.

### Track 4.1: Rare-Grade Recall Recovery & Ordinal Modeling (Fixing Grade 1 & Grade 4)
*Target gap: `cnn_v2` achieved `0.0%` sensitivity on Grade 4 (`47` samples) and `15.0%` on Grade 1 (`60` samples) despite `0.7475` QWK.*
1. **Ordinal Regression / CORAL Loss:** Replace independent 5-way categorical softmax with ordinal binary heads ($P(y > 0), P(y > 1), P(y > 2), P(y > 3)$) or a **Differentiable QWK / Earth Mover's Distance Loss** so the model respects clinical severity ordering (`0 < 1 < 2 < 3 < 4`) instead of treating Grade 4 mistakes identically to adjacent-class mistakes.
2. **Cost-Sensitive & Un-Smoothed Class Rebalancing:** Experiment with per-class Focal $\alpha$ weights, targeted oversampling / MixUp / CutMix for Grades 1, 3, and 4, and **clinically tuned decision thresholds** (prioritizing high sensitivity for referable DR `Grade ≥ 2` and urgent `Grade 3–4` cases).
3. **Higher-Resolution Input & Lightweight Backbone Benchmarks:** Compare `224×224` scratch CNN against **`384×384` / `512×512`** inputs (to preserve tiny microaneurysms and fine neovascularization) and benchmark compact pretrained backbones (**MobileNetV3-Small/Large**, **EfficientNet-B0**, **ConvNeXt-Tiny**) under the exact same leak-free `70/10/20` protocol.

### Track 4.2: Empirical Multi-Clinic Continual Learning (`E5` & `E6` Benchmarking)
*Target gap: `adapt.py` is implemented, but `E5_continual_replay` and `E6_continual_ewc` have not yet been empirically measured on external hospital data.*
1. **External Multi-Domain Evaluation:** Acquire and standardize external retinal datasets from different camera sensors and populations (e.g., **Messidor-2**, **IDRiD**, **EyePACS**, and verified clinic images) to measure cross-domain drop before adaptation.
2. **Systematic Replay vs. EWC Ablation:** Benchmark `E5_continual_replay` against `E6_continual_ewc` across multiple `ewc_lambda` values (`10`, `50`, `200`) and replay ratios, tracking:
   - **Forward Transfer:** Gain in QWK, Macro F1, and Grade 3–4 sensitivity on the new clinic validation/test cohort.
   - **Backward Transfer (Forgetting):** Retention on the original `586`-image APTOS `test_split.csv`.
3. **Dynamic Replay Buffer Management:** Upgrade `replay_buffer.csv` from a static `300`-image APTOS snapshot to **reservoir / class-balanced herding selection** so verified new-domain exemplars are also retained across sequential adaptation cycles (`v3 → v4 → v5`).
4. **Multi-Metric Promotion Gate:** Extend `adapt.py`'s promotion rule (`cand_qwk >= curr_qwk` and `cand_acc >= curr_acc - 0.01`) to also enforce **minimum referable-DR sensitivity (`Grade ≥ 2`) and Grade 4 recall floors** so overall QWK gains cannot hide silent rare-grade collapse.

### Track 4.3: Image Quality Gate, Uncertainty Calibration & Quantitative Explainability
*Target gap: `app.py` currently runs inference on any uploaded image—even blurry, dark, or non-retinal images—and outputs raw uncalibrated softmax scores.*
1. **Automated Fundus Image Quality Assessment (IQA) & OOD Gate:** Add a lightweight pre-check before inference to flag and reject:
   - Blurry images (variance of Laplacian below threshold),
   - Severely under/over-exposed scans (abnormal luminance histograms),
   - Non-fundus out-of-distribution uploads (via circular fundus geometry / embedding distance).
2. **Probability Calibration & Uncertainty Estimation:** Apply **Temperature Scaling** on `val_split.csv` and compute predictive entropy / **TTA view disagreement** (variance across the 4 TTA views or Monte Carlo Dropout passes). Route high-uncertainty cases to an explicit **"Inconclusive — Refer for Ophthalmologist Review"** state.
3. **Quantitative Grad-CAM Validation:** Validate `relu_4` attention maps against pixel-level lesion annotations (e.g., **IDRiD segmentation masks** for microaneurysms, hemorrhages, and hard exudates) using IoU / pointing-game metrics, and consider **Grad-CAM++** or **Score-CAM** for sharper localization of small lesions.

### Track 4.4: Production Clinical Architecture, Auditability & Governance
*Target gap: Current deployment is a single-process Streamlit app (`app.py`) storing verified feedback in a local CSV (`data/verified_new/labels.csv`).*
1. **Decoupled Inference Service & Edge Optimization:** Export promoted checkpoints to **ONNX Runtime** or **TFLite (FP16/INT8 quantized)** behind a **FastAPI** inference microservice with automated latency/health checks, keeping CPU inference fast for rural screening camps.
2. **Patient-Level & Dual-Eye Screening Reports:** Support paired **Left Eye (OS) / Right Eye (OD)** screening sessions per patient ID, generating a downloadable structured **PDF clinical screening report** containing original + CLAHE + Grad-CAM images, grade probabilities, and urgency guidance.
3. **Database-Backed Verification & Security:** Replace `data/verified_new/labels.csv` with a transactional database (e.g., PostgreSQL/SQLite + object storage) featuring clinician authentication, role-based access control, immutable audit logs, and PHI de-identification.
4. **Clinical Standards & Prospective Validation:** Add **DICOM / HL7 FHIR** interoperability adapters, automated data/prediction drift monitoring, and formal prospective multi-center validation studies prior to any regulatory submission (preserving the current disclaimer as a **clinical decision-support screening aid**, not a standalone diagnostic system).

---

## 5. Algorithms & Mathematical Formulations

Every algorithm and formula below is mapped directly to its implementation in the project codebase.

### 5.1 Preprocessing Algorithms (`preprocess.py`)
1. **Automatic Black-Border Cropping (`crop_black_borders`)**
   - Converts RGB to grayscale $G(r, c)$ and builds a foreground mask $M(r, c) = \mathbb{I}[G(r, c) > \tau]$ with threshold $\tau = 7$.
   - Computes tight bounding indices $r_{\min}, r_{\max}, c_{\min}, c_{\max}$ over non-zero mask rows/columns and slices $I[r_{\min}:r_{\max}+1,\; c_{\min}:c_{\max}+1]$.
2. **LAB-Space CLAHE (`apply_clahe`)**
   - Resizes cropped image to $224 \times 224$ and converts RGB $\to$ CIELAB $(L, a, b)$.
   - Applies Contrast Limited Adaptive Histogram Equalization to the $L$ channel only across $8 \times 8$ local tiles (`tileGridSize=(8, 8)`) with contrast clip limit `clipLimit=2.0`, redistributing clipped counts uniformly and mapping intensities via each tile's clipped cumulative distribution function (CDF):
     $$L'(u, v) = \operatorname{round}\!\left((L_{\max} - L_{\min}) \cdot \text{CDF}_{\text{clipped}}(L(u, v))\right)$$
   - Merges $(L', a, b)$ back to RGB without distorting lesion hues.
3. **Min-Max Pixel Normalization (`preprocess_array`)**
   $$X_{\text{norm}} = \frac{X_{\text{uint8}}}{255.0} \in [0.0, 1.0]$$

### 5.2 Domain-Randomization Augmentation (`train.py`)
Applied exclusively to the $70\%$ training split (`augment_image`):
- **Random Horizontal & Vertical Flips:** Each applied independently with probability $p = 0.5$.
- **2D Affine Rotation & Scaling:** Angle $\theta \sim U(-20^\circ, +20^\circ)$ and scale $s \sim U(0.9, 1.1)$ with `BORDER_REFLECT_101`.
- **Linear Contrast & Brightness Jitter:**
  $$I' = \operatorname{clip}\!\left(\alpha \cdot I + \beta,\; 0,\; 255\right), \quad \alpha \sim U(0.85, 1.15),\; \beta \sim U(-12, 12)$$

### 5.3 Custom 4-Block CNN Operations (`model.py`)
1. **2D Convolution ($3 \times 3$, `padding="same"`, `use_bias=False`):**
   $$Z_{i,j,k} = \sum_{m=-1}^{1}\sum_{n=-1}^{1}\sum_{c} W_{m,n,c,k}\, X_{i+m, j+n, c}$$
2. **Batch Normalization:**
   $$\hat{z} = \frac{z - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y = \gamma \hat{z} + \beta$$
3. **ReLU Activation & $2 \times 2$ Max Pooling:**
   $$\operatorname{ReLU}(x) = \max(0, x), \qquad P_{i,j,k} = \max_{p,q \in \{0,1\}} A_{2i+p,\; 2j+q,\; k}$$
4. **Global Average Pooling (`GlobalAveragePooling2D`):**
   $$g_k = \frac{1}{H \cdot W} \sum_{i=1}^{H}\sum_{j=1}^{W} A_{i,j,k} \quad (H=W=14,\; k=1\dots 256)$$
5. **Dropout ($p = 0.5$) & Softmax Output ($C = 5$ classes):**
   $$p_c = \frac{e^{z_c}}{\sum_{j=0}^{4} e^{z_j}}, \qquad \sum_{c=0}^{4} p_c = 1$$

### 5.4 Adaptive Loss, Class Weights & Optimization (`train.py`)
1. **Label Smoothing ($\varepsilon = 0.05$, $C = 5$):**
   $$\tilde{y}_c = y_c (1 - \varepsilon) + \frac{\varepsilon}{C} = 0.95\, y_c + 0.01$$
2. **Adaptive Focal Loss ($\gamma = 2.0$):**
   $$\mathcal{L}_{\text{focal}}(y, p) = -\sum_{c=0}^{4} (1 - \hat{p}_c)^{\gamma} \, \tilde{y}_c \, \log(\hat{p}_c), \qquad \hat{p}_c = \operatorname{clip}(p_c, 10^{-7}, 1 - 10^{-7})$$
3. **Sqrt-Smoothed Class Weights:**
   $$w_c^{\text{bal}} = \frac{N_{\text{train}}}{C \cdot N_c}, \qquad w_c = \sqrt{w_c^{\text{bal}}}$$
   Yielding `{0: 0.64, 1: 1.40, 2: 0.85, 3: 1.95, 4: 1.59}` on `train_split.csv`.
4. **Adam Optimizer + `ReduceLROnPlateau`:**
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad \theta_t = \theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
   Starts at $\eta_0 = 0.001$; halves $\eta \leftarrow \max(0.5\,\eta,\; 10^{-5})$ whenever `val_loss` plateaus for `3` epochs (`EarlyStopping` patience = `7`).

### 5.5 Inference, TTA & Grad-CAM (`evaluate.py`, `app.py`)
1. **4-View Test-Time Augmentation (TTA):**
   $$\bar{p} = \frac{1}{4}\Big(f(x) + f(\operatorname{flip}_H(x)) + f(\operatorname{rot}_{+10^\circ}(x)) + f(\operatorname{rot}_{-10^\circ}(x))\Big), \qquad \hat{y} = \arg\max_{c \in \{0..4\}} \bar{p}_c$$
2. **Grad-CAM on Layer `relu_4` ($A^k \in \mathbb{R}^{28 \times 28}$, $k = 1\dots 256$):**
   - Channel importance weights via global-average pooled gradients of the predicted score $y^{\hat{c}}$:
     $$\alpha_k = \frac{1}{28 \times 28} \sum_{i=1}^{28}\sum_{j=1}^{28} \frac{\partial y^{\hat{c}}}{\partial A_{i,j}^k}$$
   - ReLU-filtered & normalized heatmap and alpha-blended overlay ($\alpha = 0.4$ default):
     $$H = \frac{\max\!\left(0,\; \sum_{k=1}^{256} \alpha_k A^k\right)}{\max_{i,j}\!\left(\max\!\left(0,\; \sum_{k=1}^{256} \alpha_k A^k\right)\right) + 10^{-8}}, \qquad I_{\text{overlay}} = (1 - \alpha)\, I_{\text{cropped}} + \alpha\, I_{\text{JET}}(H)$$

### 5.6 Evaluation Metrics (`evaluate.py`)
- **Overall Accuracy & Balanced Accuracy:**
  $$\text{Accuracy} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(\hat{y}_i = y_i), \qquad \text{Balanced Acc} = \frac{1}{5}\sum_{c=0}^{4} \text{Sensitivity}_c$$
- **Per-Grade Sensitivity & Specificity:**
  $$\text{Sensitivity}_c = \frac{\text{TP}_c}{\text{TP}_c + \text{FN}_c}, \qquad \text{Specificity}_c = \frac{\text{TN}_c}{\text{TN}_c + \text{FP}_c}$$
- **Macro F1 & Weighted F1:**
  $$F_{1,c} = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}, \qquad \text{Macro F1} = \frac{1}{5}\sum_{c=0}^{4} F_{1,c}, \qquad \text{Weighted F1} = \sum_{c=0}^{4} \frac{N_c}{N} F_{1,c}$$
- **Quadratic Weighted Kappa (QWK):**
  $$W_{i,j} = \frac{(i - j)^2}{(C - 1)^2}, \qquad \kappa = 1 - \frac{\sum_{i,j} W_{i,j}\, O_{i,j}}{\sum_{i,j} W_{i,j}\, E_{i,j}}, \qquad E_{i,j} = \frac{\left(\sum_k O_{i,k}\right)\left(\sum_k O_{k,j}\right)}{N}$$
- **Macro ROC-AUC (One-vs-Rest):** Mean area under the ROC curve across all 5 binary one-vs-rest splits.

### 5.7 Continual Learning & Promotion Gate (`adapt.py`)
1. **Experience Replay Mixing:** $D_{\text{adapt}} = D_{\text{verified\_new}} \cup D_{\text{replay}}$, where $|D_{\text{replay}}| = 300$ ($60$ stratified samples/grade).
2. **Elastic Weight Consolidation (EWC, `--ewc`):**
   - Diagonal Fisher importance approximated over $B$ replay batches:
     $$F_i = \frac{1}{B}\sum_{b=1}^{B} \left(\frac{\partial \mathcal{L}_{\text{focal}}(D_{\text{replay},b}; \theta^*)}{\partial \theta_i}\right)^2$$
   - Regularized adaptation objective ($\lambda = 50.0$, Adam $\eta = 10^{-4}$):
     $$\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{focal}}(D_{\text{adapt}}; \theta) + \frac{\lambda}{2} \sum_i F_i \left(\theta_i - \theta_i^*\right)^2$$
3. **Validation Promotion Gate:**
   $$\text{Promote candidate} \iff \left(\text{QWK}_{\text{cand}} \ge \text{QWK}_{\text{curr}}\right) \land \left(\text{Acc}_{\text{cand}} \ge \text{Acc}_{\text{curr}} - 0.01\right)$$
