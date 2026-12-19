"""
Phase 8 (E4 / E5 / E6): Controlled Continual Learning + Experience Replay + Optional EWC.

What this script does (keeping exact 423,397 parameters in model.py):
1. Loads independently verified new images from data/verified_new/labels.csv.
2. Mixes them with historical samples from saved_model/replay_buffer.csv (Experience Replay).
3. Optionally computes EWC importance weights (--ewc) so critical prior weights do not drift.
4. Fine-tunes a CANDIDATE checkpoint with a small learning rate (does NOT overwrite dr_cnn.h5).
5. Evaluates current vs. candidate on the fixed validation set (saved_model/val_split.csv)
   and promotes the candidate to saved_model/dr_cnn.h5 ONLY if performance improves or holds.
"""

import argparse
from datetime import datetime
import os
import shutil
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from evaluate import evaluate_model
from preprocess import IMG_SIZE, apply_clahe
from train import REPLAY_PATH, augment_image, make_focal_loss

SAVE_DIR = "saved_model"
VERSIONS_DIR = os.path.join(SAVE_DIR, "versions")
ACTIVE_MODEL_PATH = os.path.join(SAVE_DIR, "dr_cnn.h5")
VAL_SPLIT_PATH = os.path.join(SAVE_DIR, "val_split.csv")
TEST_SPLIT_PATH = os.path.join(SAVE_DIR, "test_split.csv")

VERIFIED_DIR = os.path.join("data", "verified_new")
VERIFIED_CSV = os.path.join(VERIFIED_DIR, "labels.csv")
VERIFIED_IMG_DIR = os.path.join(VERIFIED_DIR, "images")


def load_images_from_rows(rows):
    """Load and preprocess (auto-crop + CLAHE + /255) images from (path, label) pairs."""
    images, labels = [], []
    for path, label in rows:
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            print(f"[!] Skipping unreadable image: {path}")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        enhanced = apply_clahe(img_rgb, size=IMG_SIZE).astype(np.float32) / 255.0
        images.append(enhanced)
        labels.append(int(label))
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


def load_adaptation_dataset():
    """Load verified new images and mix them with the historical Experience Replay buffer."""
    # WHY require data/verified_new/labels.csv? In medical AI, a model can be confidently wrong.
    # Training on unverified predictions causes "confirmation bias", so only human-verified labels enter.
    if not os.path.exists(VERIFIED_CSV):
        print(f"[!] No verified new dataset found at: {VERIFIED_CSV}")
        print("    Save verified images via the Streamlit app or create labels.csv (filename,diagnosis).")
        return None, None

    new_df = pd.read_csv(VERIFIED_CSV)
    if new_df.empty:
        print("[!] data/verified_new/labels.csv is empty. Add verified samples first.")
        return None, None

    new_rows = [
        (os.path.join(VERIFIED_IMG_DIR, str(r.filename)), int(r.diagnosis))
        for r in new_df.itertuples(index=False)
    ]

    # WHY mix with replay_buffer.csv (Experience Replay)?
    # Fine-tuning ONLY on new images causes "catastrophic forgetting" (the CNN forgets old APTOS grades).
    # Mixing 300 historical APTOS samples (60 per grade) forces the CNN to keep prior knowledge intact.
    replay_rows = []
    if os.path.exists(REPLAY_PATH):
        replay_df = pd.read_csv(REPLAY_PATH)
        for r in replay_df.itertuples(index=False):
            replay_rows.append((str(r.image_path), int(r.diagnosis)))
        print(f"Loaded {len(new_rows)} verified new images + {len(replay_rows)} replay buffer images.")
    else:
        print(f"[!] Replay buffer not found at {REPLAY_PATH}; adapting on new samples only.")

    all_rows = new_rows + replay_rows
    return load_images_from_rows(all_rows)


def compute_ewc_state(model, x_replay, y_replay, loss_fn):
    """Estimate Fisher importance for each trainable weight on historical replay samples."""
    # WHY EWC (Elastic Weight Consolidation)? Some CNN weights are critical for APTOS accuracy.
    # HOW: Save a snapshot of current weights (old_weights) and compute each weight's Fisher
    # importance F = average(gradient^2). Large gradient^2 means changing that weight hurts old data.
    old_weights = [tf.identity(w) for w in model.trainable_weights]
    fisher = [tf.zeros_like(w) for w in model.trainable_weights]

    # Cast one-hot labels to float32 to match the model's float32 softmax predictions in GradientTape
    y_onehot = to_categorical(y_replay, num_classes=5).astype(np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((x_replay, y_onehot)).batch(16)
    num_batches = 0

    for batch_x, batch_y in dataset:
        with tf.GradientTape() as tape:
            preds = model(batch_x, training=False)
            loss = tf.reduce_mean(loss_fn(batch_y, preds))
        grads = tape.gradient(loss, model.trainable_weights)
        for i, g in enumerate(grads):
            if g is not None:
                fisher[i] += tf.square(g)  # Accumulate squared gradient = Fisher diagonal approximation
        num_batches += 1

    if num_batches > 0:
        fisher = [f / float(num_batches) for f in fisher]
    return old_weights, fisher


def next_version_path():
    """Return the next sequential version filename like saved_model/versions/cnn_v3.h5."""
    os.makedirs(VERSIONS_DIR, exist_ok=True)
    idx = 1
    while os.path.exists(os.path.join(VERSIONS_DIR, f"cnn_v{idx}.h5")):
        idx += 1
    return os.path.join(VERSIONS_DIR, f"cnn_v{idx}.h5")


def adapt(epochs=8, batch_size=16, lr=1e-4, use_ewc=False, ewc_lambda=50.0):
    if not os.path.exists(ACTIVE_MODEL_PATH):
        print(f"[!] Active model not found at {ACTIVE_MODEL_PATH}. Run train.py first.")
        return

    x_adapt, y_adapt = load_adaptation_dataset()
    if x_adapt is None or len(x_adapt) == 0:
        return

    print(f"Loading active model: {ACTIVE_MODEL_PATH}")
    # WHY use a small lr=1e-4 (10x smaller than initial training)?
    # We only want gentle fine-tuning so existing retinal feature filters aren't overwritten.
    model = load_model(ACTIVE_MODEL_PATH, compile=False)
    loss_fn = make_focal_loss(gamma=2.0, label_smoothing=0.05)
    optimizer = Adam(learning_rate=lr)

    # Optional EWC protection weights computed on replay data
    ewc_state = None
    if use_ewc and os.path.exists(REPLAY_PATH):
        print("Computing EWC parameter importance on replay buffer...")
        replay_df = pd.read_csv(REPLAY_PATH)
        x_rep, y_rep = load_images_from_rows(
            [(str(r.image_path), int(r.diagnosis)) for r in replay_df.itertuples(index=False)]
        )
        if len(x_rep) > 0:
            ewc_state = compute_ewc_state(model, x_rep, y_rep, loss_fn)

    # Fine-tune candidate checkpoint using simple TensorFlow training loop
    print(f"\nAdapting candidate model for {epochs} epochs (lr={lr}, EWC={'ON' if ewc_state else 'OFF'})...")
    y_onehot = to_categorical(y_adapt, num_classes=5).astype(np.float32)
    indices = np.arange(len(x_adapt))

    for epoch in range(1, epochs + 1):
        np.random.shuffle(indices)
        epoch_losses = []

        for start in range(0, len(indices), batch_size):
            batch_ids = indices[start : start + batch_size]
            batch_x = np.empty((len(batch_ids), IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
            for i, idx in enumerate(batch_ids):
                img_u8 = (x_adapt[idx] * 255.0).astype(np.uint8)
                batch_x[i] = augment_image(img_u8).astype(np.float32) / 255.0
            batch_y = y_onehot[batch_ids]

            with tf.GradientTape() as tape:
                # Forward pass on the mixed (verified new + replay) batch
                preds = model(batch_x, training=True)
                loss = tf.reduce_mean(loss_fn(batch_y, preds))

                # WHY EWC penalty? Adds 0.5 * lambda * sum(F * (w - old_w)^2) to the loss:
                # important weights (high F) get a heavy penalty if they drift far from old_w,
                # while unimportant weights (low F) are free to adapt to the new verified images.
                if ewc_state is not None:
                    old_weights, fisher = ewc_state
                    ewc_penalty = 0.0
                    for w, old_w, f in zip(model.trainable_weights, old_weights, fisher):
                        ewc_penalty += tf.reduce_sum(f * tf.square(w - old_w))
                    loss += 0.5 * ewc_lambda * ewc_penalty

            # Backpropagate total loss and update the existing 423,397 weights
            grads = tape.gradient(loss, model.trainable_weights)
            optimizer.apply_gradients(zip(grads, model.trainable_weights))
            epoch_losses.append(float(loss))

        print(f"  Epoch {epoch}/{epochs} - mean loss: {np.mean(epoch_losses):.4f}")

    # Save candidate separately so we never overwrite the deployed model before validation
    os.makedirs(VERSIONS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate_path = os.path.join(VERSIONS_DIR, f"candidate_{stamp}.h5")
    model.save(candidate_path)
    print(f"\n[OK] Saved candidate checkpoint: {candidate_path}")

    # Promotion gate: compare current vs. candidate on the fixed validation split
    gate_csv = VAL_SPLIT_PATH if os.path.exists(VAL_SPLIT_PATH) else TEST_SPLIT_PATH
    print(f"\nRunning promotion gate on: {gate_csv}")
    current_metrics = evaluate_model(ACTIVE_MODEL_PATH, csv_path=gate_csv, save_outputs=False)
    candidate_metrics = evaluate_model(candidate_path, csv_path=gate_csv, save_outputs=False)

    curr_qwk = current_metrics["qwk"]
    cand_qwk = candidate_metrics["qwk"]
    curr_acc = current_metrics["test_accuracy"]
    cand_acc = candidate_metrics["test_accuracy"]

    print("\n--- Promotion Gate Summary ---")
    print(f"Current   -> Accuracy: {curr_acc*100:.2f}% | QWK: {curr_qwk:.4f}")
    print(f"Candidate -> Accuracy: {cand_acc*100:.2f}% | QWK: {cand_qwk:.4f}")

    # Promote candidate to dr_cnn.h5 ONLY if QWK holds/improves and accuracy does not drop >= 1%
    if cand_qwk >= curr_qwk and cand_acc >= curr_acc - 0.01:
        promoted_version = next_version_path()
        shutil.copy2(candidate_path, promoted_version)
        shutil.copy2(candidate_path, ACTIVE_MODEL_PATH)
        print(f"[PROMOTED] Candidate passed gate! Saved as {promoted_version} and updated {ACTIVE_MODEL_PATH}")
        if os.path.exists(TEST_SPLIT_PATH):
            tag = "E6_continual_ewc" if ewc_state else "E5_continual_replay"
            evaluate_model(ACTIVE_MODEL_PATH, csv_path=TEST_SPLIT_PATH, use_tta=True, save_outputs=True, tag=tag)
    else:
        print("[REJECTED] Candidate regressed on validation gate. Active model remains unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Controlled continual learning with Experience Replay & EWC.")
    parser.add_argument("--epochs", type=int, default=8, help="Adaptation epochs (default: 8)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Small adaptation learning rate (default: 1e-4)")
    parser.add_argument("--ewc", action="store_true", help="Enable Elastic Weight Consolidation penalty")
    parser.add_argument("--ewc_lambda", type=float, default=50.0, help="EWC regularization strength (default: 50.0)")
    args = parser.parse_args()
    adapt(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, use_ewc=args.ewc, ewc_lambda=args.ewc_lambda)
