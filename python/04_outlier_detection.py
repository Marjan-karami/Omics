"""
MLB2026 — Machine Learning in Bioinformatics
============================================
Step 4: Outlier Detection
--------------------------
Author : MLB2026 course materials

An outlier in omics data can be:
  - A genuinely unusual biological sample (potentially the most interesting!)
  - A mislabelled or contaminated sample
  - A technical failure (wrong reagent, pipetting error)

We NEVER delete outliers without investigation.
Instead we:
  1. Detect them using multiple methods
  2. Understand WHY they are extreme
  3. Decide: remove, impute, or keep with a note

Methods covered:
  A. Univariate  — Z-score threshold (> 3 SD)
  B. Univariate  — IQR method (box-plot criterion)
  C. Multivariate — Mahalanobis distance in PCA space (best for omics)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats

os.makedirs("assets/figures", exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
try:
    X_z      = pd.read_csv("assets/X_zscore.csv")
    X_imp    = pd.read_csv("assets/X_imputed.csv")
    y        = pd.read_csv("assets/y_labels.csv").squeeze()
    FEATURES = list(X_z.columns)
    print("Loaded: assets/X_zscore.csv")
except FileNotFoundError:
    from sklearn.datasets import load_breast_cancer
    from sklearn.impute import KNNImputer
    bc = load_breast_cancer()
    FEATURES = list(bc.feature_names[:10])
    X_imp = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(
        pd.DataFrame(bc.data[:, :10], columns=FEATURES)), columns=FEATURES)
    X_z  = (X_imp - X_imp.mean()) / X_imp.std()
    y    = pd.Series(bc.target)
    print("Regenerated data")


# ══════════════════════════════════════════════════════════════════════════════
# 4.1  Method A — Z-score threshold (univariate)
# ══════════════════════════════════════════════════════════════════════════════

z_scores  = X_z.abs()                          # |z| per cell
out_zscore = (z_scores > 3).any(axis=1)        # any feature > 3 SD?

print("\nMETHOD A — Z-score (|z| > 3)")
print("-" * 50)
print(f"Outlier samples : {out_zscore.sum()} / {len(out_zscore)}")
print(f"Expected by chance in normal data: ~{len(out_zscore)*0.0027:.1f} samples (0.27%)")

# Show which features trigger the flag for flagged samples
flagged_idx = np.where(out_zscore)[0]
print("\nFlagged samples and their extreme features:")
for idx in flagged_idx[:5]:   # show first 5
    extreme_feats = z_scores.iloc[idx][z_scores.iloc[idx] > 3].index.tolist()
    print(f"  Sample {idx:4d} : {', '.join([f.replace('mean ','') for f in extreme_feats])}")


# ══════════════════════════════════════════════════════════════════════════════
# 4.2  Method B — IQR method (univariate, more robust)
# ══════════════════════════════════════════════════════════════════════════════

Q1  = X_imp.quantile(0.25)
Q3  = X_imp.quantile(0.75)
IQR = Q3 - Q1

# Standard box-plot threshold: 1.5 × IQR (mild outlier)
# Conservative threshold:      3.0 × IQR (extreme outlier)
out_iqr_mild    = ((X_imp < Q1 - 1.5 * IQR) | (X_imp > Q3 + 1.5 * IQR)).any(axis=1)
out_iqr_extreme = ((X_imp < Q1 - 3.0 * IQR) | (X_imp > Q3 + 3.0 * IQR)).any(axis=1)

print("\nMETHOD B — IQR criterion")
print("-" * 50)
print(f"Mild outliers (1.5 × IQR)    : {out_iqr_mild.sum()} samples")
print(f"Extreme outliers (3.0 × IQR) : {out_iqr_extreme.sum()} samples")


# ══════════════════════════════════════════════════════════════════════════════
# 4.3  Method C — Mahalanobis distance in PCA space (multivariate, best)
# ══════════════════════════════════════════════════════════════════════════════
# This is the recommended method for omics data because:
#   - It accounts for correlations between features
#   - It works in the full multivariate space
#   - It has a proper statistical threshold (Chi-squared distribution)

from sklearn.decomposition import PCA

pca       = PCA(n_components=2)
pc_scores = pca.fit_transform(X_z)

mean_pc   = pc_scores.mean(axis=0)
cov_pc    = np.cov(pc_scores.T)
cov_inv   = np.linalg.inv(cov_pc)

# Mahalanobis distance: d^2 = (x - mu)^T * Sigma^{-1} * (x - mu)
mahal = np.array([
    (x - mean_pc) @ cov_inv @ (x - mean_pc)
    for x in pc_scores
])

# Under the null hypothesis, Mahalanobis^2 follows Chi-squared(df=2)
chi2_thresh    = stats.chi2.ppf(0.975, df=2)  # ≈ 5.99
out_mahal      = mahal > chi2_thresh

ev = pca.explained_variance_ratio_ * 100

print("\nMETHOD C — Mahalanobis distance in PCA space")
print("-" * 50)
print(f"PC1 variance explained  : {ev[0]:.1f}%")
print(f"PC2 variance explained  : {ev[1]:.1f}%")
print(f"Chi-squared threshold   : {chi2_thresh:.2f} (df=2, 97.5%)")
print(f"Multivariate outliers   : {out_mahal.sum()} samples")


# ══════════════════════════════════════════════════════════════════════════════
# 4.4  Comparison across methods
# ══════════════════════════════════════════════════════════════════════════════

comparison = pd.DataFrame({
    "Z-score (>3SD)"  : out_zscore.values,
    "IQR mild (1.5x)" : out_iqr_mild.values,
    "IQR extreme (3x)": out_iqr_extreme.values,
    "Mahalanobis"     : out_mahal,
})

# Samples flagged by ALL methods are most likely true outliers
flagged_all = comparison.all(axis=1)
print(f"\nSamples flagged by ALL four methods : {flagged_all.sum()}")
print(f"Samples flagged by at least one    : {comparison.any(axis=1).sum()}")


# ══════════════════════════════════════════════════════════════════════════════
# 4.5  Visualise
# ══════════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

COLORS = {"malignant": "#c0392b", "benign": "#2e6b4f"}

# --- Panel A: Correlation heatmap ---
corr = X_z.corr()
ax   = axes[0]
short = [f.replace("mean ", "") for f in FEATURES]
im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(FEATURES))); ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(len(FEATURES))); ax.set_yticklabels(short, fontsize=7)
ax.set_title("Feature Correlation Matrix\n(Z-score data)", fontsize=10, fontweight="bold")
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6)
plt.colorbar(im, ax=ax, shrink=0.8)

# --- Panel B: Variance raw vs z-score ---
ax = axes[1]
raw_var = X_imp.var()
z_var   = X_z.var()
x_pos   = np.arange(len(FEATURES))
ax.bar(x_pos - 0.2, raw_var / raw_var.max(), 0.4, label="Raw (rel. to max)", color="#c0392b", alpha=0.75)
ax.bar(x_pos + 0.2, z_var,                    0.4, label="Z-score (all = 1)",  color="#2e6b4f", alpha=0.75)
ax.set_xticks(x_pos); ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
ax.set_title("Feature Variance\nRaw vs Z-score Normalized", fontsize=10, fontweight="bold")
ax.set_ylabel("Variance"); ax.legend(fontsize=8)

# --- Panel C: Mahalanobis distance plot ---
ax = axes[2]
class_labels_arr = ["malignant" if yi == 0 else "benign" for yi in y]
for label, color in COLORS.items():
    mask = [lbl == label for lbl in class_labels_arr]
    ax.scatter(pc_scores[mask, 0], pc_scores[mask, 1],
               c=color, label=label, alpha=0.5, s=18, edgecolors="none")

# Draw 97.5% confidence ellipse
theta    = np.linspace(0, 2 * np.pi, 200)
eigvals, eigvecs = np.linalg.eigh(cov_pc)
ellipse_r = np.sqrt(chi2_thresh * eigvals)
ell = (eigvecs @ np.diag(ellipse_r) @ np.array([np.cos(theta), np.sin(theta)])) + mean_pc[:, None]
ax.plot(ell[0], ell[1], "k--", linewidth=1.3, label="97.5% CI ellipse")

# Highlight outliers
ax.scatter(pc_scores[out_mahal, 0], pc_scores[out_mahal, 1],
           s=60, facecolors="none", edgecolors="black", linewidths=1.5,
           zorder=5, label=f"Outliers (n={out_mahal.sum()})")

ax.set_title(f"Mahalanobis Outlier Detection\nin PCA Space (PC1 {ev[0]:.0f}% | PC2 {ev[1]:.0f}%)",
             fontsize=10, fontweight="bold")
ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)"); ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
ax.legend(fontsize=7); ax.axhline(0, color="gray", lw=0.4); ax.axvline(0, color="gray", lw=0.4)

plt.tight_layout()
plt.savefig("assets/figures/fig4_outliers.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()
print("\nFigure saved: assets/figures/fig4_outliers.png")


# ══════════════════════════════════════════════════════════════════════════════
# 4.6  What to do with outliers?
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("OUTLIER HANDLING DECISION GUIDE")
print("=" * 60)
decisions = [
    ("Black Swan Event",     "Genuinely rare biological sample",   "Keep — it may be the key finding"),
    ("Natural Variation",    "Extreme but valid measurement",      "Consider log-transform"),
    ("Sampling Error",       "Wrong tissue, contaminated sample",  "Remove the entire sample"),
    ("Wrong Scale / Unit",   "cm recorded instead of mm",         "Correct the value"),
    ("Measurement Error",    "Equipment malfunction",              "Set to NA → impute"),
]
print(f"{'Cause':<25} {'Example':<40} {'Action'}")
print("-" * 80)
for cause, ex, action in decisions:
    print(f"{cause:<25} {ex:<40} {action}")

print("\nIMPORTANT: Never replace an outlier with the median!")
print("           Set it to NA first, then use KNN imputation.")
print("\nStep 4 complete. Run 05_pca_analysis.py next.")
