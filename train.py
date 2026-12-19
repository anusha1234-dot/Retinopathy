"""
Phase 4 (E1 + E2): Train the Custom CNN with Adaptive Loss, Adaptive LR, and Clean 70/10/20 Split.

What E1 and E2 mean (Experiment tags from our Adaptive Learning plan):
- E1 (Baseline): Clean reproducible baseline (cnn_v1) evaluated on a strictly held-out 20% test set.
- E2 (Adaptive + Domain-Robust): Improves generalization with 0 extra parameters using:
    auto-crop preprocessing + brightness/contrast augmentation + Focal Loss + ReduceLROnPlateau.

What this script does (keeping exact 423,397 parameters in model.py):
1. Splits data/train.csv into:
   - 70% Training set   (used for weight updates + domain augmentation)
   - 10% Validation set (used for ReduceLROnPlateau, EarlyStopping, and ModelCheckpoint)
   - 20% Test set       (kept strictly unseen during training; evaluated later by evaluate.py)
2. Preprocesses all images (auto-crop black borders + 224x224 + CLAHE) via preprocess.py.
3. Applies domain-randomization augmentations ONLY on the 70% training set.
4. Uses Focal Loss (adaptive sample difficulty weighting) + smoothed class weights.
5. Uses ReduceLROnPlateau (adaptive learning rate) to stabilize convergence.
6. Saves versioned checkpoint -> saved_model/versions/cnn_v2.h5 (plus saved_model/dr_cnn.h5)
   and creates a stratified Experience Replay Buffer -> saved_model/replay_buffer.csv.
"""

import argparse
import json
import os
import shutil
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence, to_categorical

from model import build_cnn_model
from preprocess import IMG_SIZE, apply_clahe

CSV_PATH = os.path.join("data", "train.csv")
IMG_DIR = os.path.join("data", "train_images")
SAVE_DIR = "saved_model"
VERSIONS_DIR = os.path.join(SAVE_DIR, "versions")
MODEL_PATH = os.path.join(SAVE_DIR, "dr_cnn.h5")
HISTORY_PATH = os.path.join(SAVE_DIR, "history.json")
REPLAY_PATH = os.path.join(SAVE_DIR, "replay_buffer.csv")


def load_preprocessed_images(df, img_dir=IMG_DIR):
    """Load images from disk, auto-crop + resize + CLAHE (stored as uint8 to save RAM)."""
    images = []
    labels = []
    total = len(df)

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        img_path = os.path.join(img_dir, f"{row.id_code}.png")
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"[!] Skipping missing/unreadable image: {img_path}")
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        enhanced_rgb = apply_clahe(img_rgb, size=IMG_SIZE)
        images.append(enhanced_rgb)
        labels.append(int(row.diagnosis))

        if idx % 500 == 0 or idx == total:
            print(f"    Loaded & preprocessed {idx}/{total} images...")

    # WHY store images as uint8 (0..255) instead of float32 here?
    # uint8 uses 4x less RAM (~350 MB vs ~1.4 GB); we divide by 255.0 on-the-fly per 32-image batch.
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)


def augment_image(img):
    """Apply geometric + mild lighting/contrast augmentation (domain randomization)."""
    h, w = img.shape[:2]

    # WHY flip & rotate? Retinal lesions (microaneurysms, hemorrhages) can appear at any angle,
    # so mirroring/rotating prevents the CNN from memorizing fixed image orientations.
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)  # Horizontal mirror
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 0)  # Vertical mirror

    # HOW rotation + zoom work: getRotationMatrix2D builds a 2x3 affine matrix around the center;
    # warpAffine applies it, and BORDER_REFLECT_101 mirrors edge pixels so no sharp black corners appear.
    angle = np.random.uniform(-20, 20)
    scale = np.random.uniform(0.9, 1.1)
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    # WHY brightness/contrast jitter? Different hospital fundus cameras have different exposure;
    # scaling pixel intensity (alpha * pixel + beta) makes the CNN robust to unseen camera lighting.
    contrast = np.random.uniform(0.85, 1.15)
    brightness = np.random.uniform(-12, 12)
    img = np.clip(img.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    return img


class DRDataGenerator(Sequence):
    """Batch generator that normalizes (/255) and optionally augments images."""

    def __init__(self, x_data, y_labels, batch_size=32, augment=False, shuffle=True):
        self.x_data = x_data
        # WHY one-hot encoding (to_categorical)?
        # Our CNN ends with Dense(5, softmax), which outputs 5 probabilities (e.g. [0.1, 0.7, 0.1, 0.05, 0.05]).
        # One-hot converts integer grade 1 -> [0, 1, 0, 0, 0] so loss compares two 5-element vectors,
        # without falsely treating Grade 4 as mathematically "4x bigger" than Grade 1.
        self.y_onehot = to_categorical(y_labels, num_classes=5)
        self.batch_size = batch_size
        self.augment = augment  # WHY False on val/test? Evaluation must measure real untouched images.
        self.shuffle = shuffle
        self.indices = np.arange(len(self.x_data))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.x_data) / self.batch_size))

    def __getitem__(self, batch_idx):
        # Pick the next batch of indices and prepare float32 input array
        batch_ids = self.indices[batch_idx * self.batch_size : (batch_idx + 1) * self.batch_size]
        batch_x = np.empty((len(batch_ids), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)

        for i, idx in enumerate(batch_ids):
            img = self.x_data[idx]
            if self.augment:
                img = augment_image(img)  # Apply random augmentation on-the-fly
            batch_x[i] = img.astype(np.float32) / 255.0  # Scale pixels to [0, 1]

        batch_y = self.y_onehot[batch_ids]
        return batch_x, batch_y

    def on_epoch_end(self):
        # Reshuffle training order after each epoch so batches vary
        if self.shuffle:
            np.random.shuffle(self.indices)


def make_focal_loss(gamma=2.0, label_smoothing=0.05):
    """Adaptive Focal Loss: down-weights easy images so training focuses on hard grades."""

    def focal_loss(y_true, y_pred):
        num_classes = 5
        y_true = tf.cast(y_true, tf.float32)
        # Smooth hard 0/1 targets slightly (e.g., 1.0 -> 0.96, 0.0 -> 0.01) to prevent overconfidence
        y_smooth = y_true * (1.0 - label_smoothing) + (label_smoothing / num_classes)
        # Clip probabilities away from 0/1 so log() never produces NaN
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_smooth * tf.math.log(y_pred)
        # (1 - p)^gamma shrinks the loss on easy, confident examples and amplifies mistakes
        modulating_factor = tf.pow(1.0 - y_pred, gamma)
        return tf.reduce_sum(modulating_factor * cross_entropy, axis=-1)

    return focal_loss


def build_replay_buffer(train_df, per_grade=60):
    """Save a balanced historical replay buffer from the training split for continual learning."""
    # Sample up to 60 images from each grade (300 total) so rare grades are equally represented
    samples = []
    for grade in range(5):
        grade_df = train_df[train_df["diagnosis"] == grade]
        n = min(len(grade_df), per_grade)
        samples.append(grade_df.sample(n=n, random_state=42))

    replay_df = pd.concat(samples, ignore_index=True)
    replay_df["image_path"] = replay_df["id_code"].apply(
        lambda code: os.path.join(IMG_DIR, f"{code}.png")
    )
    replay_df.to_csv(REPLAY_PATH, index=False)
    print(f"[OK] Saved Experience Replay buffer ({len(replay_df)} images) -> {REPLAY_PATH}")


def train(epochs=30, batch_size=32, version_name="cnn_v2"):
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(VERSIONS_DIR, exist_ok=True)

    # 1. Load dataset labels
    df = pd.read_csv(CSV_PATH)
    print(f"Total dataset images: {len(df)}")

    # WHY stratify=df["diagnosis"]? APTOS is imbalanced (~5% Grade 3). Stratifying guarantees
    # Train, Val, and Test all keep the exact same grade percentages.
    # WHY random_state=42? Ensures the exact same reproducible 586-image test split every run.
    train_val_df, test_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["diagnosis"],
        random_state=42,
    )
    # WHY separate 10% Validation from the 80%? So ModelCheckpoint & ReduceLROnPlateau never
    # peek at the 20% Test set (preventing checkpoint leakage). 0.125 * 0.80 = 0.10 (10% of total).
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.125,
        stratify=train_val_df["diagnosis"],
        random_state=42,
    )

    train_df.to_csv(os.path.join(SAVE_DIR, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(SAVE_DIR, "val_split.csv"), index=False)
    test_df.to_csv(os.path.join(SAVE_DIR, "test_split.csv"), index=False)
    print(f"Split -> Train (70%): {len(train_df)} | Val (10%): {len(val_df)} | Unseen Test (20%): {len(test_df)}")

    # Save stratified Experience Replay Buffer for future continual learning (adapt.py)
    build_replay_buffer(train_df, per_grade=60)

    # 3. Load and preprocess images (Train + Val only; Test stays untouched)
    print("\nLoading training images...")
    x_train, y_train = load_preprocessed_images(train_df)
    print("Loading validation images...")
    x_val, y_val = load_preprocessed_images(val_df)

    # WHY sqrt-smoothed class weights?
    # Raw balanced weights give Grade 3 ~3.8x vs Grade 0 ~0.4x (nearly 10:1), causing loss spikes.
    # Taking np.sqrt(w) softens that ratio (~1.95 vs ~0.64) so rare grades get boosted smoothly.
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weights = {
        int(c): float(np.sqrt(w)) for c, w in zip(np.unique(y_train), raw_weights)
    }
    print("\nSmoothed class weights:", {k: round(v, 2) for k, v in class_weights.items()})

    # 5. Create generators (augment ONLY training set)
    train_gen = DRDataGenerator(x_train, y_train, batch_size=batch_size, augment=True, shuffle=True)
    val_gen = DRDataGenerator(x_val, y_val, batch_size=batch_size, augment=False, shuffle=False)

    # 6. Build exact same 423,397-param CNN and compile with Adaptive Focal Loss
    model = build_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=5)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss=make_focal_loss(gamma=2.0, label_smoothing=0.05),
        metrics=["accuracy"],
    )

    # 7. Adaptive callbacks monitored ONLY on the 10% validation set:
    # - ModelCheckpoint: saves only the lowest val_loss weights (prevents saving an overfitted final epoch).
    # - ReduceLROnPlateau: halves learning rate if val_loss stalls for 3 epochs (fine-tunes smoothly).
    # - EarlyStopping: stops training if val_loss stops improving for 7 epochs & restores best weights.
    version_path = os.path.join(VERSIONS_DIR, f"{version_name}.h5")
    callbacks = [
        ModelCheckpoint(
            version_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        # WHY ReduceLROnPlateau? ("Reduce Learning Rate On Plateau")
        # If the step size (lr=0.001) stays too big, weights bounce around the minimum and val_loss stalls.
        # HOW it works: Watches val_loss; if it does not improve for `patience=3` epochs in a row,
        # it multiplies the learning rate by `factor=0.5` (halving it: 0.001 -> 0.0005 -> 0.00025 -> 0.000125),
        # never going below `min_lr=1e-5`. This lets the CNN take smaller, steadier steps near convergence.
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    # 8. Train
    print(f"\nStarting adaptive training for up to {epochs} epochs (batch_size={batch_size})...\n")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # Promote newly trained version as active dr_cnn.h5 (v1 stays backed up in versions/)
    shutil.copy2(version_path, MODEL_PATH)

    # 9. Save training history for evaluate.py plots
    history_data = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(HISTORY_PATH, "w") as f:
        json.dump(history_data, f, indent=2)

    print(f"\n[OK] Versioned checkpoint saved : {version_path}")
    print(f"[OK] Active model updated       : {MODEL_PATH}")
    print(f"[OK] Training history saved     : {HISTORY_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom CNN with Adaptive Learning (70/10/20 split).")
    parser.add_argument("--epochs", type=int, default=30, help="Maximum training epochs (default: 30)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--version", type=str, default="cnn_v2", help="Version checkpoint name (default: cnn_v2)")
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, version_name=args.version)
