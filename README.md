# Diabetic Retinopathy Detection (Custom CNN + CLAHE + Grad-CAM)

A simple, clear, and explainable deep learning project to detect and grade **Diabetic Retinopathy (Grades 0–4)** from retinal fundus images using the **APTOS 2019** dataset.

---

## Project Files

| Phase | File | What it does |
|---|---|---|
| 1 | `eda.py` | Loads `data/train.csv`, prints grade counts (0–4), and plots class imbalance. |
| 2 | `preprocess.py` | Auto-crops dark outer borders, resizes to `224×224`, applies CLAHE, normalizes `/ 255.0`, and saves a Before/After chart. |
| 3 | `model.py` | Builds the custom 4-block CNN (`32 → 64 → 128 → 256`, `423,397` params) from scratch in Keras. |
| 4 | `train.py` | Splits data **70% train / 10% val / 20% test** (stratified), applies domain augmentation + Focal Loss + `ReduceLROnPlateau`, saves `saved_model/versions/cnn_v2.h5`, `saved_model/dr_cnn.h5`, and `saved_model/replay_buffer.csv`. |
| 5 | `evaluate.py` | Evaluates any checkpoint on the unseen 20% test set (Accuracy, Balanced Accuracy, QWK, Sensitivity/Specificity, ROC-AUC, TTA, Confusion Matrix, Curves). |
| 6 | `app.py` | Streamlit web app with auto-crop + CLAHE, optional 4-view TTA, Grad-CAM heatmap, experiment comparison, and verified-label saving. |
| 7 | `adapt.py` | Controlled continual learning with Experience Replay + optional EWC (`--ewc`) and a validation promotion gate. |
| 8 | `VIVA_GUIDE.md` | 5-slide outline and simple viva Q&A sheet. |

---

## Quick Setup & Dataset Download (APTOS 2019)

1. **Install dependencies** (already installed if using the project Python environment):
   ```bash
   pip install -r requirements.txt
   ```

2. **Download APTOS 2019 from Kaggle into `data/`**:
   - Visit: <https://www.kaggle.com/c/aptos2019-blindness-detection/data>
   - Click **Join Competition / I Understand and Accept** the rules.
   - Either download manually and extract `train.csv` and `train_images/` into `data/`, **or** use the Kaggle CLI (with your `kaggle.json` in `C:\Users\<YourUser>\.kaggle\kaggle.json`):
     ```bash
     pip install kaggle
     kaggle competitions download -c aptos2019-blindness-detection -p data --unzip
     ```
   - Final `data/` folder structure:
     ```
     data/
     ├── train.csv
     └── train_images/
         ├── 000c1434d8d7.png
         └── ...
     ```

3. **Run the Project Step by Step**:
   ```bash
   python eda.py              # Phase 1: Check dataset & plot grade counts
   python preprocess.py       # Phase 2: Save 5-image Before/After CLAHE chart
   python model.py            # Phase 3: View custom CNN architecture summary
   python train.py            # Phase 4: 70/10/20 split, adaptive Focal Loss + LR, save cnn_v2 & replay buffer
   python evaluate.py --tta   # Phase 5: Evaluate on strictly unseen 20% test set with TTA
   streamlit run app.py       # Phase 6: Launch web app with Grad-CAM & verified feedback
   python adapt.py --ewc      # Phase 7: Controlled continual learning on verified new images + replay + EWC
   ```
   See `VIVA_GUIDE.md` for your 5-slide outline and viva Q&A sheet.
