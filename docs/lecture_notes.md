# MLB2026 — Key Concepts & Lecture Notes

> A concise reference for all statistical and ML concepts covered in the worked example.

---

## 1. Omics Data Structure

Omics experiments produce a **feature matrix**:

```
         Gene1   Gene2   Gene3   ...   GeneN
Sample1   10.8    NA     12.2         14.6
Sample2  113.0  107.8   119.0        107.4
Sample3   53.6   63.1    47.0         45.0
```

| Dimension | Meaning | Typical size |
|---|---|---|
| Rows | Biological samples (patients, cells, conditions) | 10 – 10,000 |
| Columns | Measured variables (genes, proteins, metabolites) | 100 – 50,000 |

---

## 2. Missing Values (NA)

### Why they occur
- Signal below detection limit (instrument noise floor)
- Sample degradation or contamination
- Equipment failure during measurement
- Data entry / preprocessing errors

### Imputation strategies (best → worst)

| Method | Idea | When to use |
|---|---|---|
| **KNN (k=5)** | Average of 5 most similar complete samples | Default recommendation |
| **MICE** | Iterative chain of regression models | Best for complex NA patterns |
| **missForest** | Random Forest per feature | Best accuracy, slow |
| **Median** | Column median | Quick baseline |
| **Mean** | Column mean | Avoid — distorts variance |

### Key insight
> Imputation is a **supervised learning problem**:
> - Training data = rows WITHOUT missing values
> - Test data = rows WITH missing values
> - Prediction = estimated value from the model

### Quality metric: MAE
```
MAE = mean(|true_value - imputed_value|)
```
Compute by masking known values, imputing, and comparing.

---

## 3. Outlier Detection

### Definition (Grubbs, 1969)
> *"An observation that appears to deviate markedly from other members of the sample in which it occurs."*

### Univariate methods

| Method | Threshold | Formula |
|---|---|---|
| Z-score | > 3 SD | `|x - mean| / std > 3` |
| IQR mild | 1.5 × IQR | `x < Q1 - 1.5·IQR or x > Q3 + 1.5·IQR` |
| IQR extreme | 3.0 × IQR | Same with 3.0 multiplier |
| Grubbs test | p < 0.05 | Statistical test for single outlier |

### Multivariate method (recommended for omics)
**Mahalanobis distance** in PCA space:
```
d²(x) = (x - μ)ᵀ · Σ⁻¹ · (x - μ)
```
Under H₀: `d² ~ Chi²(df = number_of_PCs_used)`

Threshold: `qchisq(0.975, df=2)` ≈ 5.99

### Decision guide

| Likely cause | Action |
|---|---|
| Black Swan event (rare but real) | Investigate — may be key finding |
| Natural biological variation | Consider log-transform |
| Sampling / labelling error | Remove entire sample |
| Measurement error | Set to NA → impute |
| Wrong unit / scale | Correct the value |

> **Never replace an outlier directly with the median. Set it to NA and impute.**

---

## 4. Normalisation

### Why it matters for PCA
PCA finds directions of maximum **variance**. Features with larger numerical ranges dominate — not because they are biologically more important, but simply because they have bigger numbers.

### Method comparison

| Method | Formula | Mean after | Std after | Range | Best for |
|---|---|---|---|---|---|
| **Z-score** | `(x - μ) / σ` | 0 | 1 | Unbounded | PCA, SVM, k-NN |
| Feature scaling | `(x - min) / (max - min)` | Varies | Varies | [0, 1] | Neural networks |
| Log | `log(x + 1)` | Varies | Varies | Unbounded | Count data, RNAseq |
| Quantile norm. | Rank-based | Equal | Equal | Same as ref | Multi-batch comparison |

### Quantile Normalisation — Algorithm

```
Input: test = [80, 40, 65, 20],  reference = [100, 50, 75, 25]

Step 1: Sort test reference
        test_sorted = [20, 40, 65, 80]
        ref_sorted  = [25, 50, 75, 100]

Step 2: Pair by rank
        rank 1: 20 ↔ 25
        rank 2: 40 ↔ 50
        rank 3: 65 ↔ 75
        rank 4: 80 ↔ 100

Step 3: Replace test values with reference values at same rank
        20 → 25,  40 → 50,  65 → 75,  80 → 100

Step 4: Restore original order
        result = [100, 50, 75, 25]
```

### Log transformation for right-skewed data
Use when: data spans orders of magnitude (e.g. gene expression counts)
```python
# Python
X_log = np.log1p(X)    # log(x + 1), safe for zeros

# R
X_log = log1p(X)
```

---

## 5. Principal Component Analysis (PCA)

### Intuition
PCA rotates the data to find the **directions of maximum variance**:
- **PC1**: captures the most spread → single most informative axis
- **PC2**: perpendicular to PC1, captures second most spread
- **PC3...**: each subsequent PC captures remaining variance

### Mathematical formulation
Given a centred data matrix **X** (n × p):
```
X = U · D · Vᵀ          (Singular Value Decomposition)

Scores (PC coordinates): Z = X · V
Loadings (feature weights): V = eigenvectors of XᵀX
Variance explained: eigenvalues / sum(eigenvalues)
```

### Reading PCA output

| Output | What it tells you |
|---|---|
| **Scree plot** | How much information each PC contains |
| **Score plot** | How samples relate to each other in PC space |
| **Loadings** | Which features contribute most to each PC |
| **Biplot** | Scores + loadings together |

### Interpreting loadings

```
Feature loading on PC1 = +0.40 → feature increases along PC1 direction
Feature loading on PC1 = -0.40 → feature decreases along PC1 direction
|loading| > 0.3 → generally considered important for that PC
```

### How many PCs to keep?
- **80% rule**: keep enough PCs to explain ≥ 80% of variance
- **Kaiser criterion**: keep PCs with eigenvalue > 1
- **Scree plot elbow**: keep PCs before the bend

### Our results on breast cancer data

| PC | Variance | Cumulative | Interpretation |
|---|---|---|---|
| PC1 | ~57% | 57% | Cell size & complexity |
| PC2 | ~19% | 76% | Texture & smoothness |
| PC3 | ~9%  | 85% | Secondary shape features |

**Key result:** Malignant and benign tumors separate clearly on PC1 **without using class labels**. This is unsupervised discovery of biological structure.

---

## 6. Complete Pipeline

```
Raw omics matrix
       │
       ▼
Missing Value Imputation  (KNN k=5)
       │
       ▼
Outlier Detection          (Mahalanobis, IQR)
       │
       ├─ flag or remove outlier samples
       │
       ▼
Normalisation              (Z-score for PCA)
       │
       ├─ log-transform if features are right-skewed
       │
       ▼
PCA (prcomp / sklearn)
       │
       ├─ Scree plot → decide number of PCs
       ├─ Score plot → visualise sample structure
       ├─ Loadings  → identify driving features
       └─ Biplot    → combined view
```

> All steps are optional and their order may vary depending on data type and research question. No two published papers use exactly the same pipeline.

---

## 7. Dangers of Data Preparation

| Danger | Description | Prevention |
|---|---|---|
| **p-hacking** | Trying many methods until p < 0.05, then publishing | Pre-register analysis protocol |
| **HARKing** | Hypothesising After Results are Known | Write hypotheses before analysis |
| **Optional stopping** | Stopping data collection when result becomes significant | Fix sample size in advance |
| **Variance inflation** | Scaling noise features gives them equal weight as informative ones | Filter low-variance features before scaling |

---

## 8. R vs Python Quick Reference

| Task | Python (sklearn) | R (base/packages) |
|---|---|---|
| Load data | `load_breast_cancer()` | `data(BreastCancer)` |
| KNN impute | `KNNImputer(n_neighbors=5)` | `DMwR2::knnImputation(X, k=5)` |
| Z-score | `StandardScaler()` | `scale(X)` |
| PCA | `PCA(n_components=k)` | `prcomp(X, scale.=FALSE)` |
| Explained variance | `pca.explained_variance_ratio_` | `summary(pca)$importance[2,]` |
| Biplot | manual (matplotlib) | `biplot(pca)` or `factoextra::fviz_pca_biplot()` |
| Mahalanobis | manual (scipy) | `mahalanobis(x, center, cov)` |

---

*MLB2026 — University of Potsdam | For educational use*
