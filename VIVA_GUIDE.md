# Phase 7 (Step 10): Viva Prep & 5-Slide Presentation Guide

---

## 1. 5-Slide Presentation Outline

| Slide | Title | What to Put on the Slide |
|---|---|---|
| **Slide 1** | **Problem Statement** | Diabetic Retinopathy causes preventable blindness; manual retinal screening is slow. Goal: automatically classify retinal fundus images into **Grades 0–4** (No DR to Proliferative DR). |
| **Slide 2** | **Dataset & Split (APTOS 2019)** | `2,930` labeled fundus images (`train.csv`). Show **`saved_model/grade_distribution.png`** highlighting class imbalance (Grade 0 = `48.9%`, Grade 3 = `5.3%`). Stratified **80% Train (2,344) / 20% Test (586)** split. |
| **Slide 3** | **Preprocessing & Augmentation** | Resize `224×224` → **CLAHE** (L channel) → `/ 255.0`. Show **`saved_model/preprocessing_before_after.png`**. Train-only augmentation: horizontal flip, ±20° rotation, 10% zoom. |
| **Slide 4** | **Custom CNN Architecture** | 4 Conv blocks (`32 → 64 → 128 → 256` with `Conv2D → BatchNorm → ReLU → MaxPool`) → `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.5)` → `Dense(5, softmax)`. Total: `423,397` parameters. |
| **Slide 5** | **Results & Live Demo** | Show **`saved_model/training_curves.png`**, **`saved_model/confusion_matrix.png`**, Test Accuracy, **QWK score**, and live **Streamlit + Grad-CAM** demo (`streamlit run app.py`). |

---

## 2. One-Line Explanation for Every CNN Layer

- **Input `(224×224×3)`**: Accepts a `224×224` RGB retinal image normalized to `[0, 1]`.
- **`Conv2D(32 → 64 → 128 → 256)` (`3×3`)**: Learns spatial features — early layers detect edges/blood vessels, deeper layers detect microaneurysms, hemorrhages, and exudates.
- **`BatchNormalization`**: Stabilizes and speeds up training by normalizing feature maps inside each batch.
- **`ReLU` Activation**: Introduces non-linearity (`max(0, x)`) so the network can learn complex patterns.
- **`MaxPooling2D` (`2×2`)**: Halves height and width at each block (`224 → 112 → 56 → 28 → 14`) to reduce computation and keep dominant features.
- **`GlobalAveragePooling2D`**: Averages each of the 256 feature maps (`14×14×256` → `256`), drastically cutting parameters and preventing overfitting.
- **`Dense(128, ReLU)`**: Combines extracted retinal features to learn high-level disease patterns.
- **`Dropout(0.5)`**: Randomly turns off 50% of neurons during training so the model doesn't memorize training images.
- **`Dense(5, softmax)`**: Outputs 5 probabilities (Grades `0–4`) that sum to `1.0`.

---

## 3. Top Viva Questions & Short Answers

1. **Why did you use CLAHE instead of normal histogram equalization?**
   - Normal histogram equalization over-brightens the whole image and creates noise. **CLAHE** enhances contrast locally in small `8×8` tiles on the `L` (lightness) channel, making tiny blood vessels, microaneurysms, and exudates much clearer without distorting colors.

2. **Why divide pixel values by `255.0`?**
   - Raw pixels are `0–255`. Dividing by `255.0` scales them to `0.0–1.0`, which helps the Adam optimizer converge smoothly and fast.

3. **Why did you use `stratify=diagnosis` in the 80/20 split?**
   - Because the dataset is imbalanced (Grade 3 is only ~5%). Stratified splitting ensures all 5 grades appear in the exact same proportion in both the 80% training set and 20% test set.

4. **Why apply augmentation only on the training set, not the test set?**
   - Augmentation (flip, ±20° rotation, 10% zoom) helps the CNN generalize to different camera angles, while the 20% test set must stay untouched so evaluation reflects real unseen images.

5. **Why are Class Weights needed?**
   - Grade 0 (`1,434` images) is nearly 10× larger than Grade 3 (`154` images). Without class weights, the CNN can get high accuracy just by guessing Grade 0. Class weights penalize mistakes on rare grades more heavily.

6. **Why use Quadratic Weighted Kappa (QWK) in addition to Accuracy?**
   - DR grades are **ordered** (`0 < 1 < 2 < 3 < 4`). Misclassifying Grade 4 as Grade 0 is much worse clinically than confusing Grade 1 and Grade 2. QWK penalizes errors quadratically based on how far apart the predicted and true grades are.

7. **Why are Grades 1 (Mild) and 2 (Moderate) hardest to separate?**
   - Both stages share similar small lesions (microaneurysms and small hemorrhages), and at `224×224` resolution tiny single microaneurysms in Grade 1 are subtle and closely resemble early Grade 2.

8. **What does Grad-CAM do in the Streamlit app?**
   - Grad-CAM computes gradients of the predicted grade with respect to the last convolutional layer (`relu_4`) and creates a heatmap showing **which retinal regions** (e.g., hemorrhages or exudates) caused the model's prediction.
