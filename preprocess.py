"""
Phase 2 (Step 3 + E2): Image Preprocessing Pipeline (Auto-Crop + Resize + CLAHE + Normalize).

What this script does:
1. Reads a retinal image and converts it to RGB.
2. Crops dark outer black borders around the circular fundus (E2 domain robustness).
3. Resizes the image to 224x224 pixels.
4. Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) on the L (lightness)
   channel in LAB color space so blood vessels, microaneurysms, and exudates stand out.
5. Divides pixel values by 255.0 so all values are between 0.0 and 1.0.

Run directly (`python preprocess.py`) to test on 5 images (one from each DR grade 0-4)
and save a Before vs. After comparison chart for your viva slides.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IMG_SIZE = 224


def crop_black_borders(img_rgb, tol=7):
    """Remove dark outer margins around the retinal disc so the fundus fills the frame."""
    # WHY crop black borders? External cameras leave wide black sidebars around the eye.
    # If we resize with black bars included, the retina shrinks and looks different from APTOS images.
    # HOW: Convert to grayscale, mark pixels brighter than `tol=7` as True (retinal area),
    # then slice the array from the first to last True row and column.
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return img_rgb  # Fallback so an all-black image never causes an empty slice error

    rows = np.any(mask, axis=1)  # True for any row containing retinal pixels
    cols = np.any(mask, axis=0)  # True for any column containing retinal pixels
    r_min, r_max = np.where(rows)[0][[0, -1]]
    c_min, c_max = np.where(cols)[0][[0, -1]]
    return img_rgb[r_min : r_max + 1, c_min : c_max + 1]


def apply_clahe(img_rgb, size=IMG_SIZE):
    """Auto-crop black borders, resize to 224x224, and enhance contrast using CLAHE."""
    # Step 1: Trim dark outer margins around the retina
    cropped = crop_black_borders(img_rgb)

    # WHY resize to 224x224? A CNN requires every input image to have identical height and width.
    # 224x224 keeps enough vessel/lesion detail while staying fast to train on CPU.
    resized = cv2.resize(cropped, (size, size))

    # WHY convert RGB -> LAB? Normal histogram equalization on RGB changes colors and creates noise.
    # LAB separates Brightness (L) from Color (A, B), so CLAHE enhances vessels & microaneurysms
    # on L only without distorting red hemorrhage or yellow exudate colors.
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # HOW CLAHE works: Splits L into 8x8 local tiles and stretches contrast inside each tile,
    # while clipLimit=2.0 caps amplification so background noise isn't over-boosted.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)

    # Merge enhanced L back with untouched A/B color channels, then convert LAB -> RGB
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_rgb = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
    return enhanced_rgb


def preprocess_array(img_rgb, size=IMG_SIZE):
    """Preprocess an in-memory RGB image array -> float32 normalized to [0, 1]."""
    enhanced_rgb = apply_clahe(img_rgb, size=size)
    # WHY divide by 255.0? Raw pixels are 0..255 integers. Scaling to 0.0..1.0 float32
    # prevents large activations and helps the Adam optimizer converge smoothly.
    return enhanced_rgb.astype("float32") / 255.0


def preprocess_image(image_path, size=IMG_SIZE):
    """Read an image from disk, apply CLAHE + resize, and divide by 255."""
    # WHY cvtColor BGR->RGB? cv2.imread() loads colors in Blue-Green-Red order,
    # while TensorFlow, Matplotlib, and Streamlit expect Red-Green-Blue.
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return preprocess_array(img_rgb, size=size)


def create_before_after_demo():
    """Pick 1 image per grade (0 to 4) and save a Before vs. After comparison plot."""
    csv_path = os.path.join("data", "train.csv")
    img_dir = os.path.join("data", "train_images")
    output_path = os.path.join("saved_model", "preprocessing_before_after.png")

    sample_paths = []
    sample_labels = []

    if os.path.exists(csv_path) and os.path.exists(img_dir):
        df = pd.read_csv(csv_path)
        for grade in range(5):
            row = df[df["diagnosis"] == grade].iloc[0]
            img_path = os.path.join(img_dir, f"{row['id_code']}.png")
            if os.path.exists(img_path):
                sample_paths.append(img_path)
                sample_labels.append(f"Grade {grade} ({row['id_code']})")
    else:
        # Fallback to samples/ if dataset is not in data/
        for grade, fname in enumerate(sorted(os.listdir("samples"))):
            if fname.endswith(".png"):
                sample_paths.append(os.path.join("samples", fname))
                sample_labels.append(f"Sample Grade {grade}")

    os.makedirs("saved_model", exist_ok=True)
    fig, axes = plt.subplots(len(sample_paths), 2, figsize=(8, 3.2 * len(sample_paths)))

    for idx, (path, label) in enumerate(zip(sample_paths, sample_labels)):
        img_bgr = cv2.imread(path)
        original_rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (IMG_SIZE, IMG_SIZE))
        preprocessed = preprocess_image(path)  # float32 in [0, 1]

        axes[idx, 0].imshow(original_rgb)
        axes[idx, 0].set_title(f"Original — {label}")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(preprocessed)
        axes[idx, 1].set_title(f"After CLAHE + /255 — {label}")
        axes[idx, 1].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"[OK] Saved 5-image Before vs. After preprocessing chart to: {output_path}")


if __name__ == "__main__":
    create_before_after_demo()
