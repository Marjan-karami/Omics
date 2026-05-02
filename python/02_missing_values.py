"""
MLB2026 — Machine Learning in Bioinformatics
============================================
Step 2: Missing Value Detection & Imputation
---------------------------------------------
Author : MLB2026 course materials

Real omics experiments always produce missing values (NA):
  - Signal below instrument detection limit
  - Sample degradation or contamination
  - Equipment failure during measurement
  - Data entry / preprocessing errors

This script demonstrates:
  1. How to introduce realistic missing values
  2. How different imputation strategies work
  3. How to quantify imputation quality (MAE)
  4. Why KNN imputation outperforms simple mean/median strategies

Key concept:
  Imputation is a supervised learning problem.
  - Training data  = samples WITHOUT missing values
  - Test data      = samples WITH missing values (the NAs)
  - The imputed value = prediction from the model trained on complete data
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from sklearn.impute import SimpleImputer, KNNImputer

os.makedirs("assets/figures", exist_ok=True)

# ── Load data from Step 1 (or regenerate) ────────────────────────────────────
try:
    X = pd.read_csv("assets/X_raw.csv")
    y = pd.read_csv("assets/y_labels.csv").squeeze()
    FEATURES = list(X.columns)
    print("Loaded data from assets/X_raw.csv")
except FileNotFoundError:
    from sklearn.datasets import load_breast_cancer
    bc = load_breast_cancer()
    FEATURES = list(bc.feature_names[:10])
    X = pd.DataFrame(bc.data[:, :10], columns=FEATURES)
    y = bc.target
    print("Regenerated data from sklearn")


# ══════════════════════════════════════════════════════════════════════════════
# 2.1  Introduce 5% missing values (simulating real omics NA pattern)
# ══════════════════════════════════════════════════════════════════════════════

np.random.seed(42)
X_missing = X.copy()
n_total   = X.shape[0] * X.shape[1]
n_missing = int(0.05 * n_total)

# Randomly mask values — in practice NAs are often not fully random
# (e.g. low-intensity signals below detection limit cluster in certain samples)
rows = np.random.randint(0, X.shape[0], n_missing)
cols = np.random.randint(0, X.shape[1], n_missing)
for r, c in zip(rows, cols):
    X_missing.iloc[r, c] = np.nan

print("\nMISSING VALUE SUMMARY")
print("-" * 50)
print(f"Total values    : {n_total}")
print(f"Missing values  : {X_missing.isna().sum().sum()} ({X_missing.isna().mean().mean()*100:.1f}%)")
print("\nMissing per feature:")
for feat in FEATURES:
    n_na = X_missing[feat].isna().sum()
    pct  = n_na / len(X_missing) * 100
    print(f"  {feat:<30} {n_na:3d}  ({pct:.1f}%)")


# ══════════════════════════════════════════════════════════════════════════════
# 2.2  Imputation strategies
# ══════════════════════════════════════════════════════════════════════════════

# Strategy A — Mean imputation (simplest, often weakest)
# Replaces every NA with the column average.
# Problem: artificially creates a spike at the mean, distorts variance.
imp_mean = SimpleImputer(strategy="mean")
X_mean   = pd.DataFrame(imp_mean.fit_transform(X_missing), columns=FEATURES)

# Strategy B — Median imputation
# More robust to outliers than mean, but same structural problem.
imp_med  = SimpleImputer(strategy="median")
X_med    = pd.DataFrame(imp_med.fit_transform(X_missing), columns=FEATURES)

# Strategy C — KNN imputation, k=3
# Finds the 3 most similar complete samples (using Euclidean distance
# on non-missing features), then averages their values.
imp_knn3 = KNNImputer(n_neighbors=3)
X_knn3   = pd.DataFrame(imp_knn3.fit_transform(X_missing), columns=FEATURES)

# Strategy D — KNN imputation, k=5 (recommended default)
imp_knn5 = KNNImputer(n_neighbors=5)
X_knn5   = pd.DataFrame(imp_knn5.fit_transform(X_missing), columns=FEATURES)


# ══════════════════════════════════════════════════════════════════════════════
# 2.3  Evaluate imputation quality
# ══════════════════════════════════════════════════════════════════════════════
# We hide some KNOWN values, impute them, then measure the error.

np.random.seed(0)
test_mask = np.zeros(X.shape, dtype=bool)
ri = np.random.randint(0, X.shape[0], 60)
ci = np.random.randint(0, X.shape[1], 60)
for r, c in zip(ri, ci):
    test_mask[r, c] = True

X_eval = X.values.copy().astype(float)
true_vals = X_eval[test_mask].copy()
X_eval[test_mask] = np.nan

def mae(true, pred):
    """Mean Absolute Error."""
    return np.mean(np.abs(true - pred))

def nmae(true, pred, ref):
    """Normalized MAE (divided by std of true values for comparability)."""
    return mae(true, pred) / np.nanstd(ref)

results = {}
for name, imp in [
    ("Mean",    SimpleImputer(strategy="mean")),
    ("Median",  SimpleImputer(strategy="median")),
    ("KNN k=3", KNNImputer(n_neighbors=3)),
    ("KNN k=5", KNNImputer(n_neighbors=5)),
]:
    filled   = imp.fit_transform(X_eval)
    pred_vals = filled[test_mask]
    results[name] = {
        "MAE" : mae(true_vals, pred_vals),
        "nMAE": nmae(true_vals, pred_vals, X_eval),
    }

print("\nIMPUTATION QUALITY (evaluated on 60 held-out values)")
print("-" * 50)
print(f"{'Method':<12} {'MAE':>10} {'Normalized MAE':>16}")
print("-" * 40)
for name, res in results.items():
    print(f"{name:<12} {res['MAE']:>10.4f} {res['nMAE']:>16.4f}")

best = min(results, key=lambda k: results[k]["nMAE"])
print(f"\nBest method: {best}")


# ══════════════════════════════════════════════════════════════════════════════
# 2.4  Visualise
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

# --- Panel A: Missing value pattern ---
ax = axes[0]
miss_matrix = X_missing.isna().astype(int)
ax.imshow(miss_matrix.T, aspect="auto", cmap="Greys", vmin=0, vmax=1)
ax.set_title("Missing Value Pattern\n(black = NA)", fontsize=10, fontweight="bold")
ax.set_xlabel("Sample index (569 patients)", fontsize=9)
ax.set_ylabel("Feature", fontsize=9)
ax.set_yticks(range(len(FEATURES)))
ax.set_yticklabels([f.replace("mean ", "") for f in FEATURES], fontsize=8)

pct_series = X_missing.isna().mean() * 100
for j, p in enumerate(pct_series):
    ax.text(X_missing.shape[0] + 3, j, f"{p:.1f}%", va="center", fontsize=7, color="#888")

# --- Panel B: Distribution distortion ---
ax = axes[1]
feat_show = "mean radius"

ax.hist(X[feat_show],
        bins=30, alpha=0.55, color="#2e6b4f", label="Original", density=True)
ax.hist(X_mean[feat_show],
        bins=30, alpha=0.45, color="#c0392b", label="Mean imputed", density=True,
        linestyle="--")
ax.hist(X_knn5[feat_show],
        bins=30, alpha=0.40, color="#1a5c8f", label="KNN k=5 imputed", density=True)

ax.set_title(f'"{feat_show}"\nDistribution: Original vs Imputed', fontsize=10,
             fontweight="bold")
ax.set_xlabel("Value", fontsize=9)
ax.set_ylabel("Density", fontsize=9)
ax.legend(fontsize=8)

# --- Panel C: MAE bar chart ---
ax = axes[2]
names = list(results.keys())
nmaes = [results[n]["nMAE"] for n in names]
bar_colors = ["#aaa", "#888", "#2e6b4f", "#1a5c3f"]
bars = ax.bar(names, nmaes, color=bar_colors, edgecolor="white", linewidth=0.5)
for bar, v in zip(bars, nmaes):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
            f"{v:.4f}", ha="center", va="bottom", fontsize=9)
ax.set_title("Imputation Quality\n(Normalized MAE — lower is better)", fontsize=10,
             fontweight="bold")
ax.set_ylabel("Normalized MAE", fontsize=9)
ax.tick_params(axis="x", labelsize=9)

plt.tight_layout()
plt.savefig("assets/figures/fig2_missing_values.png", dpi=130, bbox_inches="tight",
            facecolor="white")
plt.close()
print("\nFigure saved: assets/figures/fig2_missing_values.png")


# ══════════════════════════════════════════════════════════════════════════════
# 2.5  Save imputed data for downstream scripts
# ══════════════════════════════════════════════════════════════════════════════

X_knn5.to_csv("assets/X_imputed.csv", index=False)
X_missing.to_csv("assets/X_missing.csv", index=False)
print("Saved: assets/X_imputed.csv  (KNN k=5, used in all downstream steps)")
print("\nStep 2 complete. Run 03_normalisation.py next.")
