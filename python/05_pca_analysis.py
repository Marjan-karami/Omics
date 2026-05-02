"""
MLB2026 — Machine Learning in Bioinformatics
============================================
Step 5: Principal Component Analysis (PCA)
-------------------------------------------
Author : MLB2026 course materials

PCA in one sentence:
  PCA rotates the data to find the directions of maximum variance,
  allowing you to represent high-dimensional data in 2D or 3D while
  preserving as much information as possible.

Why PCA for omics data?
  - Omics datasets have hundreds to thousands of features (genes, proteins)
  - Most features are correlated → redundant information
  - PCA compresses this into a few interpretable components
  - Enables visualization of thousands of samples on a single scatter plot

What this script covers:
  1. Fitting PCA and interpreting explained variance (scree plot)
  2. Visualising samples in PC space (score plot)
  3. Understanding which features drive each PC (loadings)
  4. Biplot: samples + feature arrows together
  5. How PCA enables unsupervised class discovery
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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

SHORT = [f.replace("mean ", "") for f in FEATURES]
COLORS = {0: "#c0392b", 1: "#2e6b4f"}
CLASS_NAMES = {0: "malignant", 1: "benign"}


# ══════════════════════════════════════════════════════════════════════════════
# 5.1  Fit PCA
# ══════════════════════════════════════════════════════════════════════════════

# Input to PCA must be z-score normalised (already done in step 3)
pca     = PCA(n_components=10)
X_pca   = pca.fit_transform(X_z)

ev      = pca.explained_variance_ratio_ * 100     # % variance per PC
ev_cum  = np.cumsum(ev)                            # cumulative %

print("=" * 60)
print("PCA RESULTS")
print("=" * 60)
print(f"\n{'PC':<6} {'Variance %':>12} {'Cumulative %':>14}")
print("-" * 34)
for i, (e, ec) in enumerate(zip(ev, ev_cum)):
    bar = "█" * int(e / 2)
    print(f"PC{i+1:<4} {e:>10.2f}%  {ec:>12.2f}%  {bar}")

print(f"\nFirst 2 PCs capture {ev_cum[1]:.1f}% of total variance")
print(f"First 3 PCs capture {ev_cum[2]:.1f}% of total variance")
print(f"\nRule of thumb: retain PCs until cumulative variance ≥ 80%")
n_80pct = np.argmax(ev_cum >= 80) + 1
print(f"→ Need {n_80pct} PCs to reach 80%")


# ══════════════════════════════════════════════════════════════════════════════
# 5.2  Feature loadings — what drives each PC?
# ══════════════════════════════════════════════════════════════════════════════
# pca.components_ shape: (n_components, n_features)
# Each row is one PC; each column is one feature's contribution (loading)

loadings = pd.DataFrame(
    pca.components_.T,
    index=FEATURES,
    columns=[f"PC{i+1}" for i in range(10)]
)

print("\nFEATURE LOADINGS (PC1 and PC2)")
print("-" * 60)
print(loadings[["PC1", "PC2"]].round(3).to_string())

print("\nTOP 5 FEATURES DRIVING PC1 (sorted by |loading|):")
pc1_sorted = loadings["PC1"].abs().sort_values(ascending=False)
for feat, val in pc1_sorted.head(5).items():
    direction = "+" if loadings.loc[feat, "PC1"] > 0 else "-"
    print(f"  {feat:<30}  loading = {direction}{val:.3f}")

print("\nInterpretation:")
print("  High positive loading on PC1 → feature increases along PC1 direction")
print("  Malignant tumors tend to score HIGH on PC1 → they have larger,")
print("  more irregular cells (radius, area, concavity all load positively)")


# ══════════════════════════════════════════════════════════════════════════════
# 5.3  Build score DataFrame for plotting
# ══════════════════════════════════════════════════════════════════════════════

df_pca = pd.DataFrame({
    "PC1"   : X_pca[:, 0],
    "PC2"   : X_pca[:, 1],
    "PC3"   : X_pca[:, 2],
    "class" : [CLASS_NAMES[yi] for yi in y],
    "target": y.values
})

print(f"\nPC1 mean — malignant : {df_pca[df_pca.target==0]['PC1'].mean():.3f}")
print(f"PC1 mean — benign    : {df_pca[df_pca.target==1]['PC1'].mean():.3f}")
print("→ The two groups separate clearly along PC1 — without using class labels")


# ══════════════════════════════════════════════════════════════════════════════
# 5.4  Visualise — four-panel PCA figure
# ══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(16, 5.5))
gs  = GridSpec(1, 4, figure=fig, wspace=0.38)

# --- Panel A: Scree plot ---
ax1 = fig.add_subplot(gs[0])
ax1.bar(range(1, 11), ev, color="#2e6b4f", alpha=0.85, edgecolor="white", linewidth=0.5,
        label="Individual")
ax1.plot(range(1, 11), ev_cum, "o-", color="#c0392b", linewidth=2,
         markersize=5, label="Cumulative", zorder=5)
ax1.axhline(80, color="#888", linestyle="--", linewidth=1, label="80% threshold")
# Annotate cumulative values
for i, ec in enumerate(ev_cum[:5]):
    ax1.annotate(f"{ec:.0f}%", xy=(i+1, ec), xytext=(i+1+0.1, ec+2),
                 fontsize=7, color="#c0392b")
ax1.set_xlabel("Principal Component", fontsize=9)
ax1.set_ylabel("Explained Variance (%)", fontsize=9)
ax1.set_title("Scree Plot\n(how much info each PC holds)", fontsize=9, fontweight="bold")
ax1.legend(fontsize=7)
ax1.set_xticks(range(1, 11))
ax1.set_xlim(0.5, 10.5)

# --- Panel B: PC1 vs PC2 score plot ---
ax2 = fig.add_subplot(gs[1])
for label_val, label_name in [(0, "malignant"), (1, "benign")]:
    mask = df_pca.target == label_val
    ax2.scatter(df_pca.loc[mask, "PC1"], df_pca.loc[mask, "PC2"],
                c=COLORS[label_val], label=label_name, alpha=0.6, s=22, edgecolors="none")
ax2.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)", fontsize=9)
ax2.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)", fontsize=9)
ax2.set_title("Score Plot — PC1 vs PC2\n(unsupervised class separation)", fontsize=9,
              fontweight="bold")
ax2.legend(fontsize=8)
ax2.axhline(0, color="gray", linewidth=0.4); ax2.axvline(0, color="gray", linewidth=0.4)

# --- Panel C: Loadings bar chart ---
ax3 = fig.add_subplot(gs[2])
lvals    = loadings["PC1"].values
lcolors  = ["#c0392b" if v > 0 else "#2e6b4f" for v in lvals]
ax3.barh(SHORT, lvals, color=lcolors, alpha=0.85, edgecolor="white")
ax3.axvline(0, color="black", linewidth=0.8)
ax3.set_xlabel("Loading on PC1", fontsize=9)
ax3.set_title("PC1 Feature Loadings\n(red=malignant direction)", fontsize=9, fontweight="bold")
ax3.tick_params(axis="y", labelsize=8)

# --- Panel D: Biplot ---
ax4 = fig.add_subplot(gs[3])
for label_val, label_name in [(0, "malignant"), (1, "benign")]:
    mask = df_pca.target == label_val
    ax4.scatter(df_pca.loc[mask, "PC1"], df_pca.loc[mask, "PC2"],
                c=COLORS[label_val], label=label_name, alpha=0.35, s=12, edgecolors="none")

# Arrow scale: match PC coordinate range
arrow_scale = 3.5 * np.sqrt(ev[0])
for i, feat in enumerate(FEATURES):
    lx = pca.components_[0, i] * arrow_scale
    ly = pca.components_[1, i] * arrow_scale
    ax4.annotate("", xy=(lx, ly), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color="#1c2b3a", lw=1.4))
    ax4.text(lx * 1.10, ly * 1.10, SHORT[i], fontsize=6.5,
             color="#1c2b3a", ha="center", va="center", fontweight="bold")

ax4.set_xlabel(f"PC1 ({ev[0]:.1f}%)", fontsize=9)
ax4.set_ylabel(f"PC2 ({ev[1]:.1f}%)", fontsize=9)
ax4.set_title("Biplot\n(samples + feature arrows)", fontsize=9, fontweight="bold")
ax4.axhline(0, color="gray", lw=0.4); ax4.axvline(0, color="gray", lw=0.4)
ax4.legend(fontsize=7)

plt.savefig("assets/figures/fig5_pca_results.png", dpi=130, bbox_inches="tight",
            facecolor="white")
plt.close()
print("\nFigure saved: assets/figures/fig5_pca_results.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5.5  Key numerical results
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("SUMMARY OF PCA RESULTS")
print("=" * 60)

# Separation quality: t-test on PC1 scores
from scipy import stats as scipy_stats
mal_scores = df_pca[df_pca.target == 0]["PC1"].values
ben_scores = df_pca[df_pca.target == 1]["PC1"].values
t_stat, p_val = scipy_stats.ttest_ind(mal_scores, ben_scores)
print(f"\nPC1 score difference (t-test): t={t_stat:.2f},  p={p_val:.2e}")
print(f"→ The separation is highly significant (p << 0.001)")

print(f"\nMalignant PC1 mean : {mal_scores.mean():+.3f} (above origin → larger cells)")
print(f"Benign    PC1 mean : {ben_scores.mean():+.3f} (below origin → smaller cells)")

print("\nTop biological interpretation:")
print("  PC1 = 'cell size & complexity axis'")
print("        → radius, area, perimeter, concavity all increase together")
print("        → malignant tumors have systematically larger, more irregular cells")
print("  PC2 = 'texture & smoothness axis' (independent of size)")
print("\nConclusion: PCA discovered the malignant/benign structure WITHOUT class labels.")
print("            This is the power of unsupervised learning on real omics data.")

# Save PCA scores
df_pca.to_csv("assets/pca_scores.csv", index=False)
pd.DataFrame(pca.components_.T, index=FEATURES,
             columns=[f"PC{i+1}" for i in range(10)]).to_csv("assets/pca_loadings.csv")
print("\nSaved: assets/pca_scores.csv | assets/pca_loadings.csv")
print("\nStep 5 complete. Run pipeline_complete.py to run all steps in sequence.")
