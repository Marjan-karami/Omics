# MLB2026 — Machine Learning in Bioinformatics
### University of Potsdam | Groth & Walther | 2026

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![R](https://img.shields.io/badge/R-4.0%2B-blue?logo=r)](https://r-project.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A complete, reproducible worked example of a **real omics data analysis pipeline** — from raw data to PCA visualization — with full code in both Python and R.

This repository accompanies the MLB2026 lecture series at the University of Potsdam and is designed as a hands-on learning resource for students studying machine learning in bioinformatics.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Analysis Pipeline](#analysis-pipeline)
- [Getting Started](#getting-started)
  - [Python Setup](#python-setup)
  - [R Setup](#r-setup)
- [Results & Figures](#results--figures)
- [Course Topics](#course-topics)
- [References](#references)
- [License](#license)

---

## Overview

This project demonstrates the **complete data preparation and analysis pipeline** for omics-style data:

```
Raw Data → Missing Value Imputation → Outlier Detection → Normalization → PCA → Interpretation
```

The analysis uses the **Wisconsin Breast Cancer dataset** as a realistic proxy for omics data (gene expression, proteomics, metabolomics), where:
- Each **row** = one biological sample (patient)
- Each **column** = one measured feature (analogous to a gene, protein, or metabolite)

The goal is **unsupervised discovery** — finding biological structure without using class labels.

---

## Dataset

| Property | Value |
|---|---|
| Name | Wisconsin Breast Cancer (Diagnostic) |
| Source | UCI ML Repository / sklearn |
| Samples | 569 patients |
| Classes | 212 malignant, 357 benign |
| Features used | 10 cell-nucleus measurements |
| Features | mean radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension |
| Missing values | 5% introduced artificially to simulate real omics data |

The 10 features are measurements from digitized images of fine needle aspirate (FNA) biopsies — directly analogous to how features are extracted in transcriptomics or proteomics experiments.

---

## Repository Structure

```
MLB2026-Omics-PCA/
│
├── README.md                        ← You are here
├── LICENSE
│
├── python/
│   ├── 01_load_explore.py           ← Load data, basic statistics
│   ├── 02_missing_values.py         ← Imputation strategies + comparison
│   ├── 03_normalisation.py          ← Z-score, feature scaling, log transform
│   ├── 04_outlier_detection.py      ← Univariate + multivariate outliers
│   ├── 05_pca_analysis.py           ← Full PCA with visualization
│   ├── 06_generate_all_plots.py     ← Reproduces all figures
│   └── pipeline_complete.py         ← Full pipeline in one script
│
├── r/
│   ├── 01_load_explore.R
│   ├── 02_missing_values.R
│   ├── 03_normalisation.R
│   ├── 04_outlier_detection.R
│   ├── 05_pca_analysis.R
│   └── pipeline_complete.R
│
├── notebooks/
│   └── MLB2026_Full_Analysis.ipynb  ← Jupyter notebook (interactive)
│
├── docs/
│   └── lecture_notes.md             ← Key concepts explained
│
└── assets/
    └── figures/                     ← All generated plots (PNG)
```

---

## Analysis Pipeline

### Step 1 — Load & Explore
Understand the structure of your data before any transformation.
- Shape, data types, class distribution
- Summary statistics per feature
- Visual inspection of the raw data matrix

### Step 2 — Missing Value Imputation
Real omics data always contains missing values (NA). We compare four strategies:

| Method | Description | Typical MAE |
|---|---|---|
| Mean | Replace NA with column mean | Worst |
| Median | Replace NA with column median | Slightly better |
| KNN (k=5) | Average of 5 most similar samples | Good |
| KNN (k=3) | Average of 3 most similar samples | Often best |

**Key insight:** Imputation is a supervised learning problem — complete samples are training data, samples with NA are test data.

### Step 3 — Normalisation
PCA is sensitive to scale. Features with larger numerical ranges dominate.

| Method | Formula | Result | Use when |
|---|---|---|---|
| Z-score | `(x - mean) / std` | mean=0, std=1 | Before PCA, most ML |
| Feature Scaling | `(x - min) / (max - min)` | [0, 1] | Neural networks |
| Log transform | `log(x + 1)` | Reduces right skew | Count data, expression |
| Quantile Norm. | Rank-based | Identical distribution | Multi-sample comparison |

### Step 4 — Outlier Detection
We use both univariate and multivariate approaches:
- **Univariate:** Z-score threshold (> 3 SD) and IQR method
- **Multivariate:** Mahalanobis distance in PCA space (Chi-squared threshold at 97.5%)

### Step 5 — PCA
Principal Component Analysis finds the directions of maximum variance:
- **PC1** explains ~57% of variance → captures tumor size & complexity
- **PC2** explains ~19% → captures texture variation
- **Together:** 76% of 10-feature information in just 2 dimensions

### Step 6 — Interpret
- **Scree plot:** How many PCs to retain?
- **Score plot:** Do samples form meaningful groups?
- **Loadings:** Which features drive each PC?
- **Biplot:** Samples + feature arrows together

---

## Getting Started

### Python Setup

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/MLB2026-Omics-PCA.git
cd MLB2026-Omics-PCA

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python python/pipeline_complete.py

# Or run step by step
python python/01_load_explore.py
python python/02_missing_values.py
python python/03_normalisation.py
python python/04_outlier_detection.py
python python/05_pca_analysis.py
```

**Requirements (`requirements.txt`):**
```
numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
matplotlib>=3.7
seaborn>=0.12
scipy>=1.11
jupyter>=1.0
```

### R Setup

```r
# Install required packages (run once)
install.packages(c(
  "ggplot2",     # plotting
  "dplyr",       # data manipulation
  "tidyr",       # reshaping
  "factoextra",  # PCA visualization
  "outliers",    # Grubbs test
  "mice"         # MICE imputation
))

# Optional but recommended
install.packages(c("DMwR2", "missForest", "bestNormalize"))

# Run the full pipeline
source("r/pipeline_complete.R")
```

---

## Results & Figures

All figures are saved to `assets/figures/` when you run the scripts.

| Figure | Description |
|---|---|
| `fig1_raw_data_matrix.png` | Heatmap of raw data — 60 samples × 10 features |
| `fig2_missing_values.png` | NA patterns, distribution distortion, MAE comparison |
| `fig3_normalisation.png` | Boxplots before/after scaling, log transform effect |
| `fig4_correlation.png` | Feature correlation heatmap + variance comparison |
| `fig5_pca_results.png` | Scree plot, PC1 vs PC2 score plot, loadings |
| `fig6_biplot_outliers.png` | Mahalanobis outlier ellipse + biplot |

### Key Result

> PCA separates malignant from benign tumors along PC1 **without ever using the class labels**. This confirms that the biological signal is strong and the data preparation pipeline is correct.

---

## Course Topics

This repository covers the following MLB2026 lecture topics:

| Week | Topic | Code |
|---|---|---|
| 1 | Data Preparation — Missing Values | `02_missing_values.*` |
| 1 | Data Preparation — Outliers | `04_outlier_detection.*` |
| 1 | Data Preparation — Normalisation | `03_normalisation.*` |
| 2 | Distance Methods, MDS, PCA | `05_pca_analysis.*` |
| 3–4 | Hierarchical & Partitional Clustering | *(upcoming)* |
| 6–8 | Supervised Learning — Continuous Endpoints | *(upcoming)* |

---

## References

- Hastie T, Tibshirani R, Friedman J. *The Elements of Statistical Learning*. 2009. [DOI](https://doi.org/10.1007/978-0-387-84858-7)
- James G et al. *An Introduction to Statistical Learning*. 2013. [DOI](https://doi.org/10.1007/978-1-4614-7138-7)
- van Buuren S, Groothuis-Oudshoorn K. *mice: Multivariate Imputation by Chained Equations in R*. JSS, 2011.
- Groth D et al. *Principal Components Analysis*. In: Computational Toxicology, 2013.
- Wolberg WH et al. *Breast Cancer Wisconsin (Diagnostic) Dataset*. UCI ML Repository, 1993.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

*MLB2026 — University of Potsdam | For educational purposes*
