"""
Phase 1 (Step 2): Exploratory Data Analysis (EDA) on APTOS 2019 Dataset.

What this script does:
1. Loads data/train.csv (columns: id_code, diagnosis).
2. Prints the number and percentage of images for each DR grade (0 to 4).
3. Saves a bar chart to saved_model/grade_distribution.png showing class imbalance.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# Paths
CSV_PATH = os.path.join("data", "train.csv")
IMG_DIR = os.path.join("data", "train_images")
OUTPUT_PLOT = os.path.join("saved_model", "grade_distribution.png")

# Human-readable labels for the 5 ICDR Diabetic Retinopathy grades
GRADE_NAMES = {
    0: "0 - No DR",
    1: "1 - Mild",
    2: "2 - Moderate",
    3: "3 - Severe",
    4: "4 - Proliferative",
}


def run_eda():
    # Step 1: Make sure the dataset CSV exists in data/ before reading it
    if not os.path.exists(CSV_PATH):
        print(f"[!] Dataset not found at: {CSV_PATH}")
        print("\nHow to download APTOS 2019 from Kaggle:")
        print("1. Go to: https://www.kaggle.com/c/aptos2019-blindness-detection/data")
        print("2. Click 'Join Competition' / Accept rules and download the dataset zip.")
        print("3. Extract 'train.csv' and 'train_images/' into the 'data/' folder.")
        print("   (Or run: kaggle competitions download -c aptos2019-blindness-detection -p data --unzip)")
        return

    # WHY check missing values? A single NaN diagnosis or missing image crashes training later.
    # HOW: isnull().sum() counts empty cells in every column of the DataFrame.
    df = pd.read_csv(CSV_PATH)
    print(f"Total records in train.csv : {len(df)}")
    print(f"Columns                    : {list(df.columns)}")
    print(f"Missing values             :\n{df.isnull().sum().to_dict()}")

    # Verify that image files on disk match train.csv entries
    if os.path.exists(IMG_DIR):
        num_images = len([f for f in os.listdir(IMG_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg"))])
        print(f"Images found in train_images/: {num_images}")
    else:
        print(f"[!] Warning: Image folder '{IMG_DIR}' not found yet.")

    # WHY count per grade? APTOS 2019 is imbalanced (Grade 0 ~49%, Grade 3 ~5%).
    # Without checking this first, a model could guess Grade 0 all the time and still get ~49% accuracy.
    # HOW: value_counts() tallies each grade; sort_index() orders them 0 -> 4.
    counts = df["diagnosis"].value_counts().sort_index()
    total = len(df)

    print("\n--- Grade Distribution (Why Class Weights Are Needed) ---")
    for grade in range(5):
        count = int(counts.get(grade, 0))
        pct = (count / total) * 100
        print(f"  {GRADE_NAMES[grade]:<20} : {count:>4} images ({pct:5.1f}%)")

    # Step 5: Plot a bar chart so class imbalance is easy to show in slides/viva
    os.makedirs("saved_model", exist_ok=True)
    labels = [GRADE_NAMES[g] for g in range(5)]
    values = [int(counts.get(g, 0)) for g in range(5)]
    colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad"]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, values, color=colors, edgecolor="black", linewidth=0.7)

    # Show exact count on top of each bar
    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 25,
            str(val),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.title("APTOS 2019 Dataset — Diabetic Retinopathy Grade Distribution")
    plt.xlabel("DR Severity Grade")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=15)
    plt.ylim(0, max(values) * 1.15 if values else 10)
    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=150)
    plt.close()

    print(f"\n[OK] Saved grade distribution chart to: {OUTPUT_PLOT}")


if __name__ == "__main__":
    run_eda()
