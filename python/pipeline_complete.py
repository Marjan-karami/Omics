"""
MLB2026 — Machine Learning in Bioinformatics
============================================
Complete Pipeline (single-file version)
-----------------------------------------
Author : MLB2026 course materials

Run this script to reproduce the entire analysis end-to-end:

  Raw Data → Imputation → Normalisation → Outliers → PCA → Figures

All figures are saved to assets/figures/.
All intermediate data CSVs are saved to assets/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy import stats

from sklearn.datasets import load_breast_cancer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

os.makedirs("assets/figures", exist_ok=True)
print("=" * 65)
print("MLB2026 — Omics Data Analysis Pipeline")
print("=" * 65)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load & Explore
# ══════════════════════════════════════════════════════════════════════════════
print("\n[1/5] Loading dataset ...")

bc       = load_breast_cancer()
FEATURES = list(bc.feature_names[:10])
SHORT    = [f.replace("mean ", "") for f in FEATURES]
X        = pd.DataFrame(bc.data[:, :10], columns=FEATURES)
y        = bc.target
CLASS_NAMES = {0: "malignant", 1: "benign"}
COLORS      = {0: "#c0392b", 1: "#2e6b4f"}

print(f"  Shape : {X.shape}  |  malignant={int((y==0).sum())}  benign={int((y==1).sum())}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Missing Value Imputation
# ══════════════════════════════════════════════════════════════════════════════
print("[2/5] Imputing missing values ...")

np.random.seed(42)
X_missing = X.copy()
n_miss    = int(0.05 * X.size)
ri = np.random.randint(0, X.shape[0], n_miss)
ci = np.random.randint(0, X.shape[1], n_miss)
for r, c in zip(ri, ci):
    X_missing.iloc[r, c] = np.nan

imp_knn5 = KNNImputer(n_neighbors=5)
X_imp    = pd.DataFrame(imp_knn5.fit_transform(X_missing), columns=FEATURES)
print(f"  Missing values : {X_missing.isna().sum().sum()} ({X_missing.isna().mean().mean()*100:.1f}%)")
print(f"  Strategy       : KNN imputation (k=5)")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Normalisation
# ══════════════════════════════════════════════════════════════════════════════
print("[3/5] Normalising (Z-score) ...")

X_z = (X_imp - X_imp.mean()) / X_imp.std()
print(f"  Mean range  : [{X_z.mean().min():.3f}, {X_z.mean().max():.3f}]  (all ≈ 0)")
print(f"  Std  range  : [{X_z.std().min():.3f}, {X_z.std().max():.3f}]   (all ≈ 1)")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — PCA
# ══════════════════════════════════════════════════════════════════════════════
print("[4/5] Running PCA ...")

pca     = PCA(n_components=10)
X_pca   = pca.fit_transform(X_z)
ev      = pca.explained_variance_ratio_ * 100
ev_cum  = np.cumsum(ev)
loadings = pd.DataFrame(pca.components_.T, index=FEATURES,
                         columns=[f"PC{i+1}" for i in range(10)])

print(f"  PC1: {ev[0]:.1f}%  |  PC2: {ev[1]:.1f}%  |  PC1+PC2: {ev_cum[1]:.1f}%")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Generate all figures
# ══════════════════════════════════════════════════════════════════════════════
print("[5/5] Generating figures ...")

# ── Figure 1: Raw data heatmap ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

subset = X.iloc[:80].copy()
scaled = (subset - subset.min()) / (subset.max() - subset.min())
im = axes[0].imshow(scaled.T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
axes[0].set_yticks(range(len(FEATURES)))
axes[0].set_yticklabels(SHORT, fontsize=8)
axes[0].set_xlabel("Sample index (first 80)", fontsize=9)
axes[0].set_title("Raw Data Matrix\n(Green=high, Red=low, scaled per feature for display)",
                   fontsize=9, fontweight="bold")
class_colors = [COLORS[y[i]] for i in range(80)]
for i, c in enumerate(class_colors):
    axes[0].add_patch(plt.Rectangle((i-0.5, -1.4), 1, 0.65, color=c, clip_on=False))
plt.colorbar(im, ax=axes[0], label="Scaled value", shrink=0.85)

axes[1].bar(["Malignant", "Benign"], [(y==0).sum(), (y==1).sum()],
             color=["#c0392b", "#2e6b4f"], edgecolor="white", width=0.5)
for i, (lbl, cnt) in enumerate(zip(["Malignant", "Benign"],
                                     [(y==0).sum(), (y==1).sum()])):
    axes[1].text(i, cnt + 4, f"n={cnt}\n({cnt/len(y)*100:.1f}%)", ha="center", fontsize=10)
axes[1].set_ylabel("Samples"); axes[1].set_title("Class Distribution", fontweight="bold")
axes[1].set_ylim(0, 420)
plt.tight_layout()
plt.savefig("assets/figures/fig1_raw_data_matrix.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()

# ── Figure 2: Missing values ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

axes[0].imshow(X_missing.isna().astype(int).T, aspect="auto", cmap="Greys")
axes[0].set_yticks(range(len(FEATURES))); axes[0].set_yticklabels(SHORT, fontsize=8)
axes[0].set_title("Missing Value Pattern\n(black = NA)", fontweight="bold", fontsize=9)
axes[0].set_xlabel("Samples", fontsize=9)

feat_show = "mean radius"
axes[1].hist(X[feat_show], bins=30, alpha=0.6, color="#2e6b4f", label="Original", density=True)
axes[1].hist(pd.DataFrame(SimpleImputer(strategy="mean").fit_transform(X_missing),
                           columns=FEATURES)[feat_show],
             bins=30, alpha=0.45, color="#c0392b", label="Mean imputed", density=True)
axes[1].hist(X_imp[feat_show], bins=30, alpha=0.45, color="#1a5c8f",
             label="KNN k=5", density=True)
axes[1].set_title(f'"{feat_show}"\nOriginal vs Imputed', fontweight="bold", fontsize=9)
axes[1].legend(fontsize=7); axes[1].set_xlabel("Value")

# MAE comparison
X_eval    = X.values.copy().astype(float)
np.random.seed(0)
ri2 = np.random.randint(0, X.shape[0], 60); ci2 = np.random.randint(0, X.shape[1], 60)
mask2 = np.zeros(X.shape, dtype=bool)
for r, c in zip(ri2, ci2): mask2[r, c] = True
X_eval[mask2] = np.nan
true2 = X.values[mask2]

methods_names, maes = [], []
for nm, imp in [("Mean", SimpleImputer(strategy="mean")),
                ("Median", SimpleImputer(strategy="median")),
                ("KNN k=3", KNNImputer(n_neighbors=3)),
                ("KNN k=5", KNNImputer(n_neighbors=5))]:
    pred = imp.fit_transform(X_eval)[mask2]
    methods_names.append(nm)
    maes.append(np.mean(np.abs(pred - true2)) / np.nanstd(X_eval))

bars = axes[2].bar(methods_names, maes, color=["#aaa","#888","#2e6b4f","#1a5c3f"],
                   edgecolor="white")
for bar, v in zip(bars, maes):
    axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
                 f"{v:.4f}", ha="center", fontsize=8)
axes[2].set_title("Imputation Quality\n(Norm. MAE — lower is better)", fontweight="bold", fontsize=9)
axes[2].set_ylabel("Normalized MAE")
plt.tight_layout()
plt.savefig("assets/figures/fig2_missing_values.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()

# ── Figure 3: Normalisation ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
X_fs = (X_imp - X_imp.min()) / (X_imp.max() - X_imp.min())

def bp(ax, data, title):
    ax.boxplot([data[f].values for f in FEATURES], labels=SHORT,
               patch_artist=True, boxprops=dict(facecolor="#e8f0fa", color="#1c2b3a"),
               medianprops=dict(color="#c0392b", linewidth=1.5),
               whiskerprops=dict(color="#1c2b3a"), capprops=dict(color="#1c2b3a"),
               flierprops=dict(marker="o", markersize=2, color="#aaa"))
    ax.set_title(title, fontweight="bold", fontsize=9)
    ax.tick_params(axis="x", labelsize=7, rotation=40)
    ax.axhline(0, color="gray", lw=0.5, ls="--")

bp(axes[0,0], X_imp, "Raw (after imputation)\nNote: wildly different scales")
bp(axes[0,1], X_z,   "Z-score normalized\nmean=0, std=1 for all features")
bp(axes[0,2], X_fs,  "Feature scaling [0,1]\nmin=0, max=1 for all features")

feat_log = "mean area"
axes[1,0].hist(X_imp[feat_log], bins=35, color="#2e6b4f", alpha=0.85, edgecolor="white")
axes[1,0].set_title(f'"{feat_log}" — Raw\n(right-skewed)', fontsize=9, fontweight="bold")

axes[1,1].hist(np.log1p(X_imp[feat_log]), bins=35, color="#1c2b3a", alpha=0.85, edgecolor="white")
axes[1,1].set_title(f'"{feat_log}" — log(x+1)\n(more symmetric)', fontsize=9, fontweight="bold")

ref_d = np.random.normal(0, 1, len(X_z))
feat_z = X_z[feat_log].values
ref_s  = np.sort(ref_d)
qn_r   = ref_s[pd.Series(feat_z).rank(method="first").astype(int).values - 1]
axes[1,2].hist(feat_z, bins=30, alpha=0.55, color="#c0392b", label="Before QN", density=True)
axes[1,2].hist(qn_r,   bins=30, alpha=0.55, color="#2e6b4f", label="After QN",  density=True)
axes[1,2].set_title("Quantile Normalisation\n(aligns to reference N(0,1))", fontsize=9, fontweight="bold")
axes[1,2].legend(fontsize=8)
plt.suptitle("Normalisation Methods Comparison", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("assets/figures/fig3_normalisation.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()

# ── Figure 4: Correlation + Variance ────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
corr = X_z.corr()
im2  = axes[0].imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1)
axes[0].set_xticks(range(len(FEATURES))); axes[0].set_xticklabels(SHORT, rotation=45, ha="right", fontsize=7)
axes[0].set_yticks(range(len(FEATURES))); axes[0].set_yticklabels(SHORT, fontsize=7)
axes[0].set_title("Feature Correlation Matrix", fontweight="bold")
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        axes[0].text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=5.5)
plt.colorbar(im2, ax=axes[0], shrink=0.85)

x_pos = np.arange(len(FEATURES))
axes[1].bar(x_pos-0.2, X_imp.var()/X_imp.var().max(), 0.4, label="Raw (rel.)", color="#c0392b", alpha=0.75)
axes[1].bar(x_pos+0.2, X_z.var(), 0.4, label="Z-score (=1)", color="#2e6b4f", alpha=0.75)
axes[1].set_xticks(x_pos); axes[1].set_xticklabels(SHORT, rotation=45, ha="right", fontsize=7)
axes[1].set_title("Feature Variance: Raw vs Z-score", fontweight="bold")
axes[1].legend(fontsize=8); axes[1].set_ylabel("Variance")
plt.tight_layout()
plt.savefig("assets/figures/fig4_correlation.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()

# ── Figure 5: PCA ────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 5.5))
gs  = GridSpec(1, 4, figure=fig, wspace=0.38)

ax1 = fig.add_subplot(gs[0])
ax1.bar(range(1,11), ev, color="#2e6b4f", alpha=0.85, edgecolor="white")
ax1.plot(range(1,11), ev_cum, "o-", color="#c0392b", lw=2, ms=5)
ax1.axhline(80, color="#888", ls="--", lw=1)
for i, ec in enumerate(ev_cum[:4]):
    ax1.annotate(f"{ec:.0f}%", xy=(i+1,ec), xytext=(i+1.15,ec+2.5), fontsize=7, color="#c0392b")
ax1.set_xlabel("PC", fontsize=9); ax1.set_ylabel("Variance %", fontsize=9)
ax1.set_title("Scree Plot", fontsize=9, fontweight="bold"); ax1.set_xticks(range(1,11))

ax2 = fig.add_subplot(gs[1])
for lv, ln in [(0,"malignant"),(1,"benign")]:
    mask = y == lv
    ax2.scatter(X_pca[mask,0], X_pca[mask,1], c=COLORS[lv], label=ln, alpha=0.6, s=22, edgecolors="none")
ax2.set_xlabel(f"PC1 ({ev[0]:.1f}%)", fontsize=9); ax2.set_ylabel(f"PC2 ({ev[1]:.1f}%)", fontsize=9)
ax2.set_title("Score Plot\n(unsupervised class separation)", fontsize=9, fontweight="bold")
ax2.legend(fontsize=8); ax2.axhline(0, color="gray", lw=0.4); ax2.axvline(0, color="gray", lw=0.4)

ax3 = fig.add_subplot(gs[2])
lvals = loadings["PC1"].values
ax3.barh(SHORT, lvals, color=["#c0392b" if v>0 else "#2e6b4f" for v in lvals], alpha=0.85, edgecolor="white")
ax3.axvline(0, color="black", lw=0.8)
ax3.set_xlabel("Loading (PC1)", fontsize=9)
ax3.set_title("PC1 Feature Loadings\n(red = malignant direction)", fontsize=9, fontweight="bold")
ax3.tick_params(axis="y", labelsize=8)

ax4 = fig.add_subplot(gs[3])
for lv, ln in [(0,"malignant"),(1,"benign")]:
    mask = y == lv
    ax4.scatter(X_pca[mask,0], X_pca[mask,1], c=COLORS[lv], label=ln, alpha=0.35, s=12, edgecolors="none")
sc = 3.5 * np.sqrt(ev[0])
for i, feat in enumerate(FEATURES):
    lx = pca.components_[0,i] * sc; ly = pca.components_[1,i] * sc
    ax4.annotate("", xy=(lx,ly), xytext=(0,0),
                 arrowprops=dict(arrowstyle="->", color="#1c2b3a", lw=1.4))
    ax4.text(lx*1.10, ly*1.10, SHORT[i], fontsize=6.5, color="#1c2b3a", ha="center", va="center", fontweight="bold")
ax4.set_xlabel(f"PC1 ({ev[0]:.1f}%)", fontsize=9); ax4.set_ylabel(f"PC2 ({ev[1]:.1f}%)", fontsize=9)
ax4.set_title("Biplot\n(samples + feature arrows)", fontsize=9, fontweight="bold")
ax4.axhline(0, color="gray", lw=0.4); ax4.axvline(0, color="gray", lw=0.4); ax4.legend(fontsize=7)

plt.savefig("assets/figures/fig5_pca_results.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()

# ── Figure 6: Outlier detection ──────────────────────────────────────────────
pca2       = PCA(n_components=2)
pc2_scores = pca2.fit_transform(X_z)
mean_pc    = pc2_scores.mean(axis=0)
cov_pc     = np.cov(pc2_scores.T)
cov_inv    = np.linalg.inv(cov_pc)
mahal      = np.array([(x-mean_pc)@cov_inv@(x-mean_pc) for x in pc2_scores])
chi2_t     = stats.chi2.ppf(0.975, df=2)
out_mask   = mahal > chi2_t
ev2        = pca2.explained_variance_ratio_ * 100

fig, axes  = plt.subplots(1, 2, figsize=(13, 5))
for lv, ln in [(0,"malignant"),(1,"benign")]:
    mask = y == lv
    axes[0].scatter(pc2_scores[mask,0], pc2_scores[mask,1],
                    c=COLORS[lv], label=ln, alpha=0.5, s=18, edgecolors="none")
theta   = np.linspace(0, 2*np.pi, 200)
eigvals, eigvecs = np.linalg.eigh(cov_pc)
ell_r   = np.sqrt(chi2_t * eigvals)
ell     = (eigvecs @ np.diag(ell_r) @ np.array([np.cos(theta), np.sin(theta)])) + mean_pc[:,None]
axes[0].plot(ell[0], ell[1], "k--", lw=1.3, label="97.5% CI ellipse")
axes[0].scatter(pc2_scores[out_mask,0], pc2_scores[out_mask,1],
                s=55, facecolors="none", edgecolors="black", lw=1.5, zorder=5,
                label=f"Outliers (n={out_mask.sum()})")
axes[0].set_title(f"Mahalanobis Outlier Detection\n(PC1 {ev2[0]:.0f}% | PC2 {ev2[1]:.0f}%)",
                   fontweight="bold", fontsize=9)
axes[0].set_xlabel(f"PC1 ({ev2[0]:.1f}%)"); axes[0].set_ylabel(f"PC2 ({ev2[1]:.1f}%)")
axes[0].legend(fontsize=7); axes[0].axhline(0, color="gray", lw=0.4); axes[0].axvline(0, color="gray", lw=0.4)

for lv, ln in [(0,"malignant"),(1,"benign")]:
    mask = y == lv
    axes[1].scatter(pc2_scores[mask,0], pc2_scores[mask,1],
                    c=COLORS[lv], label=ln, alpha=0.35, s=12, edgecolors="none")
sc2 = 3.5 * np.sqrt(ev2[0])
for i, feat in enumerate(FEATURES):
    lx = pca2.components_[0,i]*sc2; ly = pca2.components_[1,i]*sc2
    axes[1].annotate("", xy=(lx,ly), xytext=(0,0),
                     arrowprops=dict(arrowstyle="->", color="#1c2b3a", lw=1.4))
    axes[1].text(lx*1.10, ly*1.10, SHORT[i], fontsize=6.5, color="#1c2b3a",
                 ha="center", va="center", fontweight="bold")
axes[1].set_title("Biplot — Feature Directions\n(arrows show feature contribution to each PC)",
                   fontweight="bold", fontsize=9)
axes[1].set_xlabel(f"PC1 ({ev2[0]:.1f}%)"); axes[1].set_ylabel(f"PC2 ({ev2[1]:.1f}%)")
axes[1].axhline(0, color="gray", lw=0.4); axes[1].axvline(0, color="gray", lw=0.4); axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig("assets/figures/fig6_outliers_biplot.png", dpi=130, bbox_inches="tight", facecolor="white")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("PIPELINE COMPLETE — SUMMARY")
print("=" * 65)
print(f"  Dataset         : {X.shape[0]} samples × {X.shape[1]} features")
print(f"  Missing values  : {int(0.05*X.size)} ({5:.0f}%) → imputed with KNN k=5")
print(f"  Normalisation   : Z-score (mean=0, std=1)")
print(f"  Outliers        : {out_mask.sum()} samples outside 97.5% Mahalanobis ellipse")
print(f"  PCA PC1         : {ev[0]:.1f}% variance")
print(f"  PCA PC2         : {ev[1]:.1f}% variance")
print(f"  PC1+PC2         : {ev_cum[1]:.1f}% of 10-feature information")
print(f"\n  Key finding     : Malignant/benign tumors separate clearly on PC1")
print(f"                    WITHOUT using class labels — unsupervised discovery")
print("\n  Figures saved   : assets/figures/ (6 PNG files)")
print("=" * 65)
