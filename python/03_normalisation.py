"""
MLB2026 — Machine Learning in Bioinformatics
============================================
Step 3: Normalisation & Data Transformation
--------------------------------------------
Author : MLB2026 course materials

Why normalisation matters before PCA:
  PCA finds directions of maximum VARIANCE.
  If "mean area" ranges 0–2500 and "mean smoothness" ranges 0.05–0.16,
  area will completely dominate — not because it is biologically more
  important, but simply because it has larger numbers.
  Normalisation gives every feature equal weight.

Methods covered:
  1. Z-score (standard scaling)       — most common before PCA
  2. Feature scaling (min-max)        — maps to [0, 1]
  3. Log transformation               — fixes right-skewed distributions
  4. Quantile normalisation           — aligns full distribution to reference
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from scipy import stats

os.makedirs("assets/figures", exist_ok=True)

# ── Load imputed data from Step 2 ────────────────────────────────────────────
try:
    X_imp = pd.read_csv("assets/X_imputed.csv")
    FEATURES = list(X_imp.columns)
    print("Loaded: assets/X_imputed.csv")
except FileNotFoundError:
    from sklearn.datasets import load_breast_cancer
    from sklearn.impute import KNNImputer
    bc = load_breast_cancer()
    FEATURES = list(bc.feature_names[:10])
    X_raw = pd.DataFrame(bc.data[:, :10], columns=FEATURES)
    X_imp = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(X_raw), columns=FEATURES)
    print("Regenerated imputed data")


# ══════════════════════════════════════════════════════════════════════════════
# 3.1  Z-score normalisation  (mean=0, std=1)
# ══════════════════════════════════════════════════════════════════════════════

def z_score(df):
    """Subtract mean and divide by standard deviation (per column)."""
    return (df - df.mean()) / df.std()

X_z = z_score(X_imp)

print("\nZ-SCORE VERIFICATION")
print("-" * 50)
print("Mean per feature (should all be ≈ 0.0):")
print(X_z.mean().round(4).to_string())
print("\nStd per feature (should all be ≈ 1.0):")
print(X_z.std().round(4).to_string())

# Equivalent using sklearn:
# from sklearn.preprocessing import StandardScaler
# X_z = pd.DataFrame(StandardScaler().fit_transform(X_imp), columns=FEATURES)


# ══════════════════════════════════════════════════════════════════════════════
# 3.2  Feature scaling (min-max normalisation → [0, 1])
# ══════════════════════════════════════════════════════════════════════════════

def feature_scaling(df):
    """Map each feature to the range [0, 1]."""
    return (df - df.min()) / (df.max() - df.min())

X_fs = feature_scaling(X_imp)

print("\nFEATURE SCALING VERIFICATION")
print("-" * 50)
print("Min per feature (should all be 0.0):", X_fs.min().round(4).values)
print("Max per feature (should all be 1.0):", X_fs.max().round(4).values)


# ══════════════════════════════════════════════════════════════════════════════
# 3.3  Log transformation  (for right-skewed features)
# ══════════════════════════════════════════════════════════════════════════════

# log1p = log(x + 1), avoids log(0) which would be -infinity
X_log = np.log1p(X_imp)

print("\nSHAPIRO-WILK NORMALITY TEST (p-value; p > 0.05 = roughly normal)")
print("-" * 60)
print(f"{'Feature':<30} {'Raw p-value':>14} {'Log-transformed':>16}")
print("-" * 60)
for feat in FEATURES:
    _, p_raw = stats.shapiro(X_imp[feat].dropna())
    _, p_log = stats.shapiro(X_log[feat].dropna())
    flag = "✓ improved" if p_log > p_raw else ""
    print(f"{feat:<30} {p_raw:>14.4f} {p_log:>16.4f}  {flag}")


# ══════════════════════════════════════════════════════════════════════════════
# 3.4  Quantile normalisation  (align distributions)
# ══════════════════════════════════════════════════════════════════════════════

def quantile_normalise(df, reference=None):
    """
    Quantile normalisation across all columns of a DataFrame.

    Algorithm:
      1. Sort each column independently.
      2. Replace each rank with the ROW-MEAN at that rank across all columns.
      3. Re-assign values back to their original positions using the ranks.

    If a 1D reference array is provided, align to that distribution instead.
    """
    if reference is not None:
        ref_sorted = np.sort(reference)
        result = df.apply(lambda col: ref_sorted[
            pd.Series(col).rank(method="first").astype(int).values - 1
        ])
        return result

    # Multi-column quantile normalisation (standard approach)
    sorted_df   = pd.DataFrame(np.sort(df.values, axis=0),
                                index=df.index, columns=df.columns)
    row_means   = sorted_df.mean(axis=1)
    result = df.rank(method="first").astype(int).apply(
        lambda col: row_means.values[col.values - 1]
    )
    return result

X_qn = quantile_normalise(X_z)

print("\nQUANTILE NORMALISATION: Mean per feature (should be equal):")
print(X_qn.mean().round(4).to_string())


# ══════════════════════════════════════════════════════════════════════════════
# 3.5  Visualise all methods
# ══════════════════════════════════════════════════════════════════════════════

short_names = [f.replace("mean ", "") for f in FEATURES]
fig, axes = plt.subplots(2, 3, figsize=(15, 7))

# Row 1: Boxplots of all features under three scaling methods
def boxplot_features(ax, data, title):
    ax.boxplot([data[f].values for f in FEATURES],
               labels=short_names,
               patch_artist=True,
               boxprops=dict(facecolor="#e8f0fa", color="#1c2b3a"),
               medianprops=dict(color="#c0392b", linewidth=1.5),
               whiskerprops=dict(color="#1c2b3a"),
               capprops=dict(color="#1c2b3a"),
               flierprops=dict(marker="o", markersize=2, color="#888"))
    ax.set_title(title, fontweight="bold", fontsize=10)
    ax.tick_params(axis="x", labelsize=7, rotation=40)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

boxplot_features(axes[0, 0], X_imp, "Raw data (after imputation)\nNote: wildly different scales")
boxplot_features(axes[0, 1], X_z,   "Z-score normalized\nmean=0, std=1 for all features")
boxplot_features(axes[0, 2], X_fs,  "Feature scaling [0, 1]\nmin=0, max=1 for all features")

# Row 2: Log transformation effect on a skewed feature
feat_log = "mean area"
axes[1, 0].hist(X_imp[feat_log], bins=35, color="#2e6b4f", alpha=0.8, edgecolor="white")
axes[1, 0].set_title(f'"{feat_log}" — Raw\nRight-skewed (many small, few very large)',
                      fontsize=9, fontweight="bold")
axes[1, 0].set_xlabel("Value"); axes[1, 0].set_ylabel("Count")

axes[1, 1].hist(np.log1p(X_imp[feat_log]), bins=35, color="#1c2b3a", alpha=0.8, edgecolor="white")
axes[1, 1].set_title(f'"{feat_log}" — log(x+1)\nMuch more symmetric after log',
                      fontsize=9, fontweight="bold")
axes[1, 1].set_xlabel("log(Value + 1)")

# Quantile normalisation illustration
ref_dist = np.random.normal(0, 1, len(X_z))
feat_qn  = X_z["mean area"].values
qn_result = quantile_normalise(
    pd.DataFrame(feat_qn, columns=["x"]),
    reference=ref_dist
)["x"].values

axes[1, 2].hist(feat_qn,   bins=30, alpha=0.55, color="#c0392b",  label="Before QN (z-score)", density=True)
axes[1, 2].hist(qn_result, bins=30, alpha=0.55, color="#2e6b4f",  label="After QN (→ Normal)", density=True)
axes[1, 2].set_title('Quantile Normalisation\n"mean area" aligned to N(0,1) reference',
                      fontsize=9, fontweight="bold")
axes[1, 2].set_xlabel("Value"); axes[1, 2].legend(fontsize=8)

plt.suptitle("Normalisation Methods Comparison", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("assets/figures/fig3_normalisation.png", dpi=130, bbox_inches="tight",
            facecolor="white")
plt.close()
print("\nFigure saved: assets/figures/fig3_normalisation.png")


# ══════════════════════════════════════════════════════════════════════════════
# 3.6  Decision guide: which method to use?
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("NORMALISATION METHOD DECISION GUIDE")
print("=" * 60)
guide = [
    ("Z-score",          "Before PCA, SVM, k-NN, linear models",  "Most common default"),
    ("Feature scaling",  "Neural networks, algorithms needing [0,1]", "Sensitive to outliers"),
    ("Log transform",    "Count data (RNAseq), right-skewed data", "Add 1 to avoid log(0)"),
    ("Quantile norm.",   "Multi-sample comparison, microarrays",   "Strongest alignment"),
    ("No scaling",       "Decision trees, Random Forest",          "Tree splits are scale-invariant"),
]
print(f"{'Method':<20} {'Use when':<42} {'Note'}")
print("-" * 80)
for m, u, n in guide:
    print(f"{m:<20} {u:<42} {n}")


# ══════════════════════════════════════════════════════════════════════════════
# 3.7  Save normalised data
# ══════════════════════════════════════════════════════════════════════════════

X_z.to_csv("assets/X_zscore.csv", index=False)
print("\nSaved: assets/X_zscore.csv  (used in PCA step)")
print("\nStep 3 complete. Run 04_outlier_detection.py next.")
