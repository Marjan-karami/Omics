"""
MLB2026 — Machine Learning in Bioinformatics
============================================
Step 1: Load & Explore the Dataset
------------------------------------
Author : MLB2026 course materials
Dataset: Wisconsin Breast Cancer (sklearn)

This script demonstrates how to load a real biomedical dataset that
mirrors the structure of omics data (rows = samples, columns = features),
inspect its basic properties, and produce an initial visual overview.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from sklearn.datasets import load_breast_cancer

# ── Output directory ─────────────────────────────────────────────────────────
os.makedirs("assets/figures", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# 1.1  Load the dataset
# ══════════════════════════════════════════════════════════════════════════════

bc = load_breast_cancer()

# Use the first 10 features — analogous to 10 genes / proteins / metabolites
FEATURES = list(bc.feature_names[:10])

X = pd.DataFrame(bc.data[:, :10], columns=FEATURES)
y = bc.target           # 0 = malignant,  1 = benign
labels = bc.target_names  # ['malignant', 'benign']

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Shape           : {X.shape[0]} samples  ×  {X.shape[1]} features")
print(f"Class counts    : malignant={int((y==0).sum())}  benign={int((y==1).sum())}")
print(f"Missing values  : {X.isna().sum().sum()}")
print()


# ══════════════════════════════════════════════════════════════════════════════
# 1.2  Summary statistics
# ══════════════════════════════════════════════════════════════════════════════

desc = X.describe().T
desc["cv"] = desc["std"] / desc["mean"]   # coefficient of variation

print("SUMMARY STATISTICS (per feature)")
print("-" * 60)
print(desc[["mean", "std", "min", "max", "cv"]].round(3).to_string())
print()

# Key insight: features span very different scales
print("NOTE: 'mean area' ranges 0–2500, 'mean smoothness' ranges 0.05–0.16.")
print("      This scale difference MUST be addressed before PCA or clustering.")
print()


# ══════════════════════════════════════════════════════════════════════════════
# 1.3  Class-wise statistics
# ══════════════════════════════════════════════════════════════════════════════

print("MEAN VALUES PER CLASS")
print("-" * 60)
X_labelled = X.copy()
X_labelled["class"] = ["malignant" if yi == 0 else "benign" for yi in y]
class_means = X_labelled.groupby("class").mean().T
class_means["ratio M/B"] = (class_means["malignant"] / class_means["benign"]).round(2)
print(class_means.round(3).to_string())
print()
print("Interpretation: Malignant tumors have consistently LARGER values for")
print("radius, area, perimeter, and concavity — the key discriminating features.")


# ══════════════════════════════════════════════════════════════════════════════
# 1.4  Visualise the raw data matrix
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# --- Heatmap (first 80 samples) ---
ax = axes[0]
subset = X.iloc[:80].copy()
scaled = (subset - subset.min()) / (subset.max() - subset.min())   # min-max for display only

im = ax.imshow(scaled.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
ax.set_yticks(range(len(FEATURES)))
ax.set_yticklabels([f.replace("mean ", "") for f in FEATURES], fontsize=8)
ax.set_xlabel("Sample index (first 80 samples)", fontsize=9)
ax.set_title("Raw Data Matrix — 10 features × 80 samples\n"
             "(Green=high, Red=low, scaled per feature for display)", fontsize=10, fontweight="bold")

# Class colour bar below x-axis
class_colors = ["#c0392b" if y[i] == 0 else "#2e6b4f" for i in range(80)]
for i, c in enumerate(class_colors):
    ax.add_patch(plt.Rectangle((i - 0.5, -1.4), 1, 0.65, color=c, clip_on=False))
ax.text(-3, -1.0, "Class:", fontsize=7, va="center", ha="right")

plt.colorbar(im, ax=ax, label="Scaled value", shrink=0.85)

# --- Class distribution bar chart ---
ax2 = axes[1]
class_labels = ["Malignant", "Benign"]
class_counts = [(y == 0).sum(), (y == 1).sum()]
bar_colors   = ["#c0392b", "#2e6b4f"]
bars = ax2.bar(class_labels, class_counts, color=bar_colors, edgecolor="white", width=0.5)
for bar, cnt in zip(bars, class_counts):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
             f"n={cnt}\n({cnt/len(y)*100:.1f}%)", ha="center", fontsize=10)
ax2.set_ylabel("Number of samples", fontsize=10)
ax2.set_title("Class Distribution\n569 patients total", fontsize=10, fontweight="bold")
ax2.set_ylim(0, 420)

plt.tight_layout()
plt.savefig("assets/figures/fig1_raw_data_matrix.png", dpi=130, bbox_inches="tight",
            facecolor="white")
plt.close()
print("\nFigure saved: assets/figures/fig1_raw_data_matrix.png")


# ══════════════════════════════════════════════════════════════════════════════
# 1.5  Save data for downstream scripts
# ══════════════════════════════════════════════════════════════════════════════

X.to_csv("assets/X_raw.csv", index=False)
pd.Series(y, name="target").to_csv("assets/y_labels.csv", index=False)
print("Data saved: assets/X_raw.csv | assets/y_labels.csv")
print("\nStep 1 complete. Run 02_missing_values.py next.")
