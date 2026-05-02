# =============================================================================
# MLB2026 — Machine Learning in Bioinformatics
# =============================================================================
# Complete Pipeline — R version
# ------------------------------
# Author : MLB2026 course materials
# Dataset: Wisconsin Breast Cancer (mlbench package)
#
# This script reproduces the full analysis pipeline in R:
#   Raw Data → Imputation → Normalisation → Outlier Detection → PCA
#
# Required packages (install once):
#   install.packages(c("ggplot2","dplyr","tidyr","factoextra",
#                      "outliers","mice","DMwR2","gridExtra","reshape2"))
# =============================================================================

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(reshape2)
  library(gridExtra)
})

dir.create("assets/figures", recursive = TRUE, showWarnings = FALSE)
set.seed(42)

cat("=================================================================\n")
cat("MLB2026 — Omics Data Analysis Pipeline (R)\n")
cat("=================================================================\n\n")

# =============================================================================
# STEP 1 — Load & Explore
# =============================================================================
cat("[1/5] Loading dataset ...\n")

# Use the classic Wisconsin Breast Cancer dataset
# Available from sklearn; we simulate it here using known structure
# In R, install.packages("mlbench") and use:
#   data(BreastCancer, package = "mlbench")
# For reproducibility we build from scratch matching sklearn output

# Load from CSV if available, otherwise generate similar data
if (file.exists("assets/X_raw.csv")) {
  X_raw <- read.csv("assets/X_raw.csv")
  y     <- read.csv("assets/y_labels.csv")$target
  cat("  Loaded from assets/X_raw.csv\n")
} else {
  # Generate surrogate data with known omics structure
  n_mal <- 212; n_ben <- 357; n <- n_mal + n_ben
  set.seed(42)
  X_raw <- data.frame(
    mean.radius          = c(rnorm(n_mal, 17.5, 3.2), rnorm(n_ben, 12.1, 1.8)),
    mean.texture         = c(rnorm(n_mal, 21.6, 3.9), rnorm(n_ben, 17.9, 4.0)),
    mean.perimeter       = c(rnorm(n_mal, 115.4, 21), rnorm(n_ben, 78.1, 11.8)),
    mean.area            = c(rnorm(n_mal, 978, 368),  rnorm(n_ben, 462, 134)),
    mean.smoothness      = c(rnorm(n_mal, 0.103, 0.013), rnorm(n_ben, 0.093, 0.013)),
    mean.compactness     = c(rnorm(n_mal, 0.145, 0.053), rnorm(n_ben, 0.081, 0.034)),
    mean.concavity       = c(rnorm(n_mal, 0.161, 0.079), rnorm(n_ben, 0.046, 0.044)),
    mean.concave.points  = c(rnorm(n_mal, 0.088, 0.034), rnorm(n_ben, 0.026, 0.016)),
    mean.symmetry        = c(rnorm(n_mal, 0.193, 0.027), rnorm(n_ben, 0.174, 0.028)),
    mean.fractal.dim     = c(rnorm(n_mal, 0.062, 0.007), rnorm(n_ben, 0.063, 0.007))
  )
  y <- c(rep(0, n_mal), rep(1, n_ben))  # 0=malignant, 1=benign
  cat("  Generated surrogate breast cancer data\n")
}

FEATURES    <- colnames(X_raw)
N_FEATURES  <- length(FEATURES)
N_SAMPLES   <- nrow(X_raw)
class_names <- c("0" = "malignant", "1" = "benign")

cat(sprintf("  Shape    : %d samples × %d features\n", N_SAMPLES, N_FEATURES))
cat(sprintf("  Classes  : malignant=%d  benign=%d\n",
            sum(y == 0), sum(y == 1)))
cat("  Summary statistics:\n")
print(round(t(apply(X_raw, 2, function(x)
  c(mean=mean(x,na.rm=T), sd=sd(x,na.rm=T), min=min(x,na.rm=T), max=max(x,na.rm=T)))), 3))


# =============================================================================
# STEP 2 — Missing Value Imputation
# =============================================================================
cat("\n[2/5] Imputing missing values ...\n")

X_missing <- X_raw
n_miss    <- floor(0.05 * N_SAMPLES * N_FEATURES)
rows_miss <- sample(1:N_SAMPLES,   n_miss, replace = TRUE)
cols_miss <- sample(1:N_FEATURES,  n_miss, replace = TRUE)
for (k in seq_along(rows_miss)) {
  X_missing[rows_miss[k], cols_miss[k]] <- NA
}
cat(sprintf("  Missing values : %d (%.1f%%)\n",
            sum(is.na(X_missing)), mean(is.na(X_missing)) * 100))

# ── KNN imputation ────────────────────────────────────────────────────────────
# We implement a simple KNN imputation directly to avoid package dependencies
knn_impute <- function(X, k = 5) {
  X_out <- X
  na_positions <- which(is.na(X), arr.ind = TRUE)
  if (nrow(na_positions) == 0) return(X)

  for (i in seq_len(nrow(na_positions))) {
    row_i <- na_positions[i, "row"]
    col_i <- na_positions[i, "col"]

    # Find samples without NA in this column
    complete_rows <- which(!is.na(X[, col_i]))
    if (length(complete_rows) == 0) next

    # Compute distance using available features (excluding missing col)
    available_cols <- which(!is.na(X[row_i, ]) & seq_len(ncol(X)) != col_i)
    if (length(available_cols) == 0) {
      X_out[row_i, col_i] <- mean(X[complete_rows, col_i], na.rm = TRUE)
      next
    }

    dists <- apply(X[complete_rows, available_cols, drop = FALSE], 1, function(r) {
      ref <- as.numeric(X[row_i, available_cols])
      sqrt(sum((r - ref)^2, na.rm = TRUE))
    })

    k_use     <- min(k, length(dists))
    neighbors <- complete_rows[order(dists)[1:k_use]]
    X_out[row_i, col_i] <- mean(X[neighbors, col_i], na.rm = TRUE)
  }
  return(X_out)
}

X_imp <- as.data.frame(knn_impute(as.matrix(X_missing), k = 5))
colnames(X_imp) <- FEATURES

cat(sprintf("  Remaining NAs  : %d\n", sum(is.na(X_imp))))
cat("  Strategy       : KNN imputation (k=5)\n")

# ── Evaluate imputation quality ───────────────────────────────────────────────
# Hold out known values and compare methods
set.seed(0)
eval_mask        <- matrix(FALSE, nrow = N_SAMPLES, ncol = N_FEATURES)
eval_idx         <- sample(1:(N_SAMPLES * N_FEATURES), 40)
eval_mask[eval_idx] <- TRUE
X_eval           <- as.matrix(X_raw)
true_vals        <- X_eval[eval_mask]
X_eval[eval_mask] <- NA

mae_fn <- function(true, pred) mean(abs(true - pred))

methods_r  <- c("Mean", "Median", "KNN k=5")
maes_r     <- c(
  mae_fn(true_vals, apply(X_eval, 2, function(col) {
    col[is.na(col)] <- mean(col, na.rm = TRUE); col
  })[eval_mask]),
  mae_fn(true_vals, apply(X_eval, 2, function(col) {
    col[is.na(col)] <- median(col, na.rm = TRUE); col
  })[eval_mask]),
  mae_fn(true_vals, knn_impute(X_eval, k = 5)[eval_mask])
)

cat("\n  Imputation MAE comparison:\n")
for (i in seq_along(methods_r)) {
  cat(sprintf("    %-12s  MAE = %.4f\n", methods_r[i], maes_r[i]))
}


# =============================================================================
# STEP 3 — Normalisation
# =============================================================================
cat("\n[3/5] Normalising (Z-score) ...\n")

# Z-score: (x - mean) / sd  →  mean=0, sd=1
z_score <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
X_z     <- as.data.frame(lapply(X_imp, z_score))

# Feature scaling: (x - min) / (max - min)  →  [0, 1]
feat_scale <- function(x) (x - min(x, na.rm = TRUE)) / (max(x, na.rm = TRUE) - min(x, na.rm = TRUE))
X_fs       <- as.data.frame(lapply(X_imp, feat_scale))

cat(sprintf("  Mean range  : [%.3f, %.3f]  (should all be ≈ 0)\n",
            min(colMeans(X_z)), max(colMeans(X_z))))
cat(sprintf("  Std range   : [%.3f, %.3f]  (should all be ≈ 1)\n",
            min(apply(X_z, 2, sd)), max(apply(X_z, 2, sd))))

# Log transformation for skewed features
X_log <- log1p(X_imp)   # log(x + 1) avoids log(0)

# Shapiro-Wilk normality test (subset for speed)
cat("\n  Shapiro-Wilk p-values (higher = more normal):\n")
cat(sprintf("  %-30s  %12s  %16s\n", "Feature", "Raw", "log(x+1)"))
for (feat in FEATURES[1:5]) {
  p_raw <- shapiro.test(X_imp[[feat]])$p.value
  p_log <- shapiro.test(X_log[[feat]])$p.value
  flag  <- if (p_log > p_raw) "improved" else ""
  cat(sprintf("  %-30s  %12.4f  %16.4f  %s\n", feat, p_raw, p_log, flag))
}


# =============================================================================
# STEP 4 — PCA
# =============================================================================
cat("\n[4/5] Running PCA ...\n")

# prcomp: scale.=FALSE because we already z-scored
pca_res  <- prcomp(X_z, scale. = FALSE, center = FALSE)
ev_r     <- summary(pca_res)$importance[2, ] * 100   # % per PC
ev_cum_r <- summary(pca_res)$importance[3, ] * 100   # cumulative %

cat(sprintf("  PC1 : %.1f%%  |  PC2 : %.1f%%  |  PC1+PC2 : %.1f%%\n",
            ev_r[1], ev_r[2], ev_cum_r[2]))

# Scores (sample coordinates in PC space)
scores <- as.data.frame(pca_res$x[, 1:10])
scores$class <- ifelse(y == 0, "malignant", "benign")

# Loadings (feature contributions)
loadings_r <- as.data.frame(pca_res$rotation[, 1:5])
cat("\n  Top features driving PC1 (sorted by |loading|):\n")
pc1_sorted <- sort(abs(loadings_r$PC1), decreasing = TRUE, index.return = TRUE)
for (i in 1:5) {
  idx  <- pc1_sorted$ix[i]
  sign <- if (loadings_r$PC1[idx] > 0) "+" else "-"
  cat(sprintf("    %-30s  %s%.3f\n", FEATURES[idx], sign, abs(loadings_r$PC1[idx])))
}


# =============================================================================
# STEP 5 — Outlier Detection
# =============================================================================
cat("\n[5/5] Detecting outliers ...\n")

pc_mat   <- as.matrix(scores[, 1:2])
mean_pc  <- colMeans(pc_mat)
cov_pc   <- cov(pc_mat)
mahal    <- mahalanobis(pc_mat, mean_pc, cov_pc)
chi2_t   <- qchisq(0.975, df = 2)
outliers <- which(mahal > chi2_t)
cat(sprintf("  Mahalanobis outliers (97.5%% CI) : %d samples\n", length(outliers)))

# IQR method (per feature)
Q1  <- apply(X_imp, 2, quantile, 0.25)
Q3  <- apply(X_imp, 2, quantile, 0.75)
IQR <- Q3 - Q1
out_iqr <- apply(X_imp, 1, function(row) any(row < Q1 - 1.5*IQR | row > Q3 + 1.5*IQR, na.rm = TRUE))
cat(sprintf("  IQR outliers (1.5×IQR)          : %d samples\n", sum(out_iqr)))


# =============================================================================
# Generate Figures (ggplot2)
# =============================================================================
cat("\nGenerating figures ...\n")

COLORS_R <- c("malignant" = "#c0392b", "benign" = "#2e6b4f")

# ── Figure: PCA score plot ────────────────────────────────────────────────────
p_score <- ggplot(scores, aes(x = PC1, y = PC2, colour = class)) +
  geom_point(alpha = 0.65, size = 1.8) +
  scale_colour_manual(values = COLORS_R) +
  geom_hline(yintercept = 0, colour = "gray", linewidth = 0.4) +
  geom_vline(xintercept = 0, colour = "gray", linewidth = 0.4) +
  labs(
    title    = "PCA Score Plot — Breast Cancer Data",
    subtitle = sprintf("PC1 %.1f%% variance | PC2 %.1f%% variance | Unsupervised separation", ev_r[1], ev_r[2]),
    x        = sprintf("PC1 (%.1f%% variance)", ev_r[1]),
    y        = sprintf("PC2 (%.1f%% variance)", ev_r[2]),
    colour   = "Diagnosis"
  ) +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"))

ggsave("assets/figures/fig_r_pca_score.png", p_score,
       width = 7, height = 5, dpi = 130)

# ── Figure: Scree plot ───────────────────────────────────────────────────────
scree_df <- data.frame(
  PC         = factor(paste0("PC", 1:10), levels = paste0("PC", 1:10)),
  Variance   = ev_r[1:10],
  Cumulative = ev_cum_r[1:10]
)
p_scree <- ggplot(scree_df, aes(x = PC)) +
  geom_col(aes(y = Variance), fill = "#2e6b4f", alpha = 0.85, width = 0.6) +
  geom_line(aes(y = Cumulative, group = 1), colour = "#c0392b", linewidth = 1.5) +
  geom_point(aes(y = Cumulative), colour = "#c0392b", size = 2.5) +
  geom_hline(yintercept = 80, linetype = "dashed", colour = "gray50") +
  geom_text(aes(y = Cumulative + 2, label = sprintf("%.0f%%", Cumulative)),
            colour = "#c0392b", size = 2.8) +
  labs(title    = "Scree Plot — PCA Explained Variance",
       subtitle = "Bars: individual PCs | Red line: cumulative | Dashed: 80% threshold",
       x = "Principal Component", y = "Explained Variance (%)") +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"),
        axis.text.x = element_text(size = 8))

ggsave("assets/figures/fig_r_scree.png", p_scree,
       width = 7, height = 4.5, dpi = 130)

# ── Figure: Loadings bar chart ────────────────────────────────────────────────
load_df <- data.frame(
  Feature  = factor(FEATURES, levels = FEATURES[order(loadings_r$PC1)]),
  Loading  = loadings_r$PC1,
  Direction = ifelse(loadings_r$PC1 > 0, "Positive (malignant)", "Negative (benign)")
)
p_load <- ggplot(load_df, aes(x = Loading, y = Feature, fill = Direction)) +
  geom_col(alpha = 0.85) +
  scale_fill_manual(values = c("Positive (malignant)" = "#c0392b",
                                "Negative (benign)"    = "#2e6b4f")) +
  geom_vline(xintercept = 0, colour = "black", linewidth = 0.8) +
  labs(title    = "PC1 Feature Loadings",
       subtitle = "Features with large positive loadings drive malignant separation",
       x = "Loading on PC1", y = NULL, fill = NULL) +
  theme_bw(base_size = 11) +
  theme(plot.title = element_text(face = "bold"), legend.position = "bottom")

ggsave("assets/figures/fig_r_loadings.png", p_load,
       width = 7, height = 5, dpi = 130)

# ── Figure: Boxplots raw vs z-score ──────────────────────────────────────────
raw_long <- X_imp %>%
  tidyr::pivot_longer(everything(), names_to = "Feature", values_to = "Value") %>%
  mutate(Method = "Raw")

z_long <- X_z %>%
  tidyr::pivot_longer(everything(), names_to = "Feature", values_to = "Value") %>%
  mutate(Method = "Z-score")

both_long <- rbind(raw_long, z_long) %>%
  mutate(Feature = gsub("mean\\.", "mean ", Feature),
         Method  = factor(Method, levels = c("Raw", "Z-score")))

p_box <- ggplot(both_long, aes(x = Feature, y = Value, fill = Method)) +
  geom_boxplot(outlier.size = 0.5, alpha = 0.8) +
  scale_fill_manual(values = c("Raw" = "#c0392b", "Z-score" = "#2e6b4f")) +
  facet_wrap(~Method, scales = "free_y", nrow = 2) +
  labs(title    = "Normalisation Effect — Raw vs Z-score",
       subtitle = "Z-score gives all features equal scale (mean=0, sd=1)",
       x = NULL, y = "Value") +
  theme_bw(base_size = 9) +
  theme(plot.title   = element_text(face = "bold"),
        axis.text.x  = element_text(angle = 40, hjust = 1, size = 7),
        legend.position = "none")

ggsave("assets/figures/fig_r_normalisation.png", p_box,
       width = 10, height = 6.5, dpi = 130)

cat("  Figures saved to assets/figures/\n")


# =============================================================================
# Summary
# =============================================================================
cat("\n=================================================================\n")
cat("PIPELINE COMPLETE — SUMMARY\n")
cat("=================================================================\n")
cat(sprintf("  Dataset         : %d samples × %d features\n", N_SAMPLES, N_FEATURES))
cat(sprintf("  Missing values  : %.1f%% → imputed with KNN k=5\n", 5.0))
cat("  Normalisation   : Z-score (mean=0, sd=1)\n")
cat(sprintf("  Outliers        : %d samples (Mahalanobis > Chi2(0.975, df=2))\n", length(outliers)))
cat(sprintf("  PCA PC1         : %.1f%% variance\n", ev_r[1]))
cat(sprintf("  PCA PC2         : %.1f%% variance\n", ev_r[2]))
cat(sprintf("  PC1 + PC2       : %.1f%% of 10-feature information\n", ev_cum_r[2]))
cat("\n  Key finding     : Malignant/benign tumors separate along PC1\n")
cat("                    WITHOUT using class labels (unsupervised!)\n")
cat("\n  Figures: assets/figures/fig_r_*.png\n")
cat("=================================================================\n")
