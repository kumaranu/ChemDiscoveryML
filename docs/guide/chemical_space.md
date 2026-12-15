# Chemical Space Analysis

Visualize, analyze, and understand your molecular dataset.

## Overview

Chemical space analysis helps you:

1. **Visualize** your dataset in 2D (see clusters, outliers)
2. **Assess diversity** (how varied is your dataset?)
3. **Detect outliers** (unusual molecules that might confound training)
4. **Evaluate coverage** (does test set come from same space as training?)
5. **Plan experiments** (what regions need more data?)

## Dimensionality Reduction

Convert high-dimensional fingerprints/descriptors to 2D/3D for visualization.

### PCA (Principal Component Analysis)

**What it does**: Linear projection preserving maximum variance.

```python
from chemical_space_analysis.space import DimensionalityReduction

# Fingerprint matrix: (n_molecules, n_features)
X = ...  # e.g., (100, 2048) for Morgan fingerprints

# Project to 2D
X_pca, pca_model = DimensionalityReduction.pca(X, n_components=2)

# X_pca shape: (100, 2)
# pca_model: fitted sklearn PCA object

# Plot with matplotlib
import matplotlib.pyplot as plt
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA Projection of Molecular Space")
plt.show()
```

**Advantages**:
- Fast and deterministic
- Interpretable (PC1 = "weight", PC2 = "polarity", etc.)

**Disadvantages**:
- May miss non-linear patterns
- Assumes linear structure

### t-SNE (t-Distributed Stochastic Neighbor Embedding)

**What it does**: Non-linear projection preserving local neighborhoods.

```python
# Project to 2D (better at showing clusters)
X_tsne, tsne_model = DimensionalityReduction.tsne(X, n_components=2, perplexity=30)

# Color by activity
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_activity, cmap='RdYlGn', alpha=0.6)
plt.colorbar(label="Activity")
plt.title("t-SNE: Molecular Clusters by Activity")
plt.show()
```

**Advantages**:
- Reveals clusters and structure
- Better visualization than PCA

**Disadvantages**:
- Slow for large datasets (> 10,000 molecules)
- Non-deterministic (different runs → different plots)
- Distances don't have meaning

**Parameters**:
- `perplexity` (5-50): Balance local/global structure. Higher = focus on global.
- `learning_rate` (10-1000): Training speed. Usually auto.
- `n_iter` (250-1000): More iterations = better convergence.

### UMAP (Uniform Manifold Approximation and Projection)

**What it does**: Non-linear projection preserving both local and global structure.

```python
X_umap, umap_model = DimensionalityReduction.umap(X, n_components=2)

plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y_activity, cmap='RdYlGn', alpha=0.6)
plt.colorbar(label="Activity")
plt.title("UMAP: Molecular Space with Activity")
plt.show()
```

**Advantages**:
- Fast (better than t-SNE for large datasets)
- Preserves both local and global structure
- Distances have more meaning

**Disadvantages**:
- More complex (more hyperparameters)
- Requires tuning for best results

**When to use**:
- Large dataset (> 5,000): Use UMAP
- Small dataset (< 5,000): Use PCA + t-SNE
- Publication: Use PCA (most interpretable)

## Clustering & Diversity

### Assess Molecular Diversity

```python
from chemical_space_analysis.space import ChemicalSpaceAnalyzer

# How diverse is your dataset?
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)

print(f"Mean pairwise Tanimoto distance: {diversity['mean_distance']:.3f}")
print(f"Std pairwise distance:           {diversity['std_distance']:.3f}")
print(f"Min pairwise distance:           {diversity['min_distance']:.3f}")
print(f"Max pairwise distance:           {diversity['max_distance']:.3f}")
```

**Interpretation**:
- **Mean distance = 0.5**: Moderate diversity
- **Mean distance = 0.7**: High diversity (scattered molecules)
- **Mean distance = 0.2**: Low diversity (similar molecules)

### Clustering Analysis

Identify structural clusters:

```python
# K-means clustering (k=5 clusters)
clustering = ChemicalSpaceAnalyzer.clustering_analysis(X, n_clusters=5)

print(f"Number of clusters: {len(clustering['cluster_centers'])}")
print(f"Cluster sizes: {clustering['cluster_sizes']}")

# Visualize clusters
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clustering['labels'], cmap='tab10', alpha=0.6)
plt.title("Molecular Clusters")
plt.show()
```

**Use for**:
- Identifying chemical series
- Understanding data structure
- Stratified sampling

## Outlier Detection

Find unusual molecules:

```python
# Isolation Forest: identifies molecular outliers
outliers, scores = ChemicalSpaceAnalyzer.outlier_detection(X, contamination=0.05)

print(f"Number of outliers: {sum(outliers)}")  # ~5% of data
print(f"Outlier molecules: {np.where(outliers)[0]}")

# Visualize
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
colors = ['red' if o else 'blue' for o in outliers]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.6)
plt.title("Outlier Molecules")
plt.show()
```

**Interpretation**:
- **Score > 0**: Outlier (more unusual)
- **Score < 0**: Normal
- **Score near 1**: Likely outlier
- **Score near 0**: Normal

**Use for**:
- Quality control (remove poor-quality compounds)
- Understanding extremes (why is this molecule unusual?)
- Detecting measurement errors

## Coverage Analysis

Assess whether test set comes from same chemical space as training:

```python
# Train on 80% of molecules, test on 20%
X_train, X_test = X[:80], X[80:]

# How similar is test to train?
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X_train, X_test)

print(f"Train space coverage: {coverage['train_space_coverage']:.1%}")
print(f"Min distance to train: {coverage['min_distance_to_train']:.3f}")
```

**Interpretation**:
- **Coverage = 100%**: Test molecules are very similar to training
- **Coverage = 50%**: Test molecules are somewhat different
- **Coverage = 10%**: Test molecules are very different (extrapolation)

**What it means**:
- **High coverage (>80%)**: Model should perform well (interpolation)
- **Low coverage (<30%)**: Be cautious; model is extrapolating

## Complete Example: Analyze Your Dataset

```python
from chemical_space_analysis.space import DimensionalityReduction, ChemicalSpaceAnalyzer
import matplotlib.pyplot as plt
import numpy as np

# Your molecular fingerprints
X = ...  # (100, 2048)
y = ...  # Activities
molecules = [...]  # RDKit Mol objects

# 1. Visualize
print("=== Visualization ===")
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
X_tsne, _ = DimensionalityReduction.tsne(X, n_components=2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
axes[0].set_title("PCA")
axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis')
axes[1].set_title("t-SNE")
plt.show()

# 2. Assess Diversity
print("\n=== Diversity ===")
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)
print(f"Mean pairwise distance: {diversity['mean_distance']:.3f}")
print(f"Std:                    {diversity['std_distance']:.3f}")

# 3. Cluster Analysis
print("\n=== Clustering ===")
clustering = ChemicalSpaceAnalyzer.clustering_analysis(X, n_clusters=5)
print(f"Cluster sizes: {clustering['cluster_sizes']}")

# 4. Outlier Detection
print("\n=== Outliers ===")
outliers, scores = ChemicalSpaceAnalyzer.outlier_detection(X, contamination=0.05)
print(f"Found {sum(outliers)} outliers")
outlier_indices = np.where(outliers)[0]
print(f"Outlier molecule indices: {outlier_indices}")

# 5. Coverage Analysis
print("\n=== Coverage ===")
X_train, X_test = X[:80], X[80:]
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X_train, X_test)
print(f"Test coverage: {coverage['train_space_coverage']:.1%}")
print(f"Min distance to train: {coverage['min_distance_to_train']:.3f}")
```

## Practical Workflow

### Before Model Training

```python
# 1. Load data
molecules = load_molecules(...)
X = calculate_descriptors(...)
y = load_activities(...)

# 2. Analyze
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)
outliers, _ = ChemicalSpaceAnalyzer.outlier_detection(X)

# 3. Decide
if diversity['mean_distance'] < 0.3:
    print("Warning: Low diversity dataset")
if sum(outliers) > 0.1 * len(X):
    print("Warning: Many outliers")
    
# 4. Optionally remove outliers
X_clean = X[~outliers]
y_clean = y[~outliers]
molecules_clean = [m for m, o in zip(molecules, outliers) if not o]
```

### After Train/Test Split

```python
# 1. Split scaffold-aware
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(...)

# 2. Assess coverage
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X_train, X_test)
if coverage['train_space_coverage'] < 0.3:
    print("Warning: Test set is very different from training")
    print("Model performance will likely be worse")
```

## Common Questions

### Q: Should I remove outliers?

**A**: It depends:
- **Remove if**: Outliers are measurement errors or failed compounds
- **Keep if**: Outliers are real, valid molecules (useful for model robustness)
- **Compromise**: Train on clean data, test on all data

### Q: Which dimensionality reduction should I use?

**A**: 
- **Publication**: PCA (most interpretable)
- **Exploration**: t-SNE (shows clusters best)
- **Large dataset**: UMAP (fast + good structure)

### Q: What diversity should I target?

**A**: For good QSAR models, aim for:
- **Mean distance**: 0.4-0.6 (good coverage of chemical space)
- **Std distance**: 0.1-0.2 (not too clustered)

## See Also

- [Quick Start](../examples/quick_start.md) — Full example
- [Workflow Example](../examples/workflow.md) — End-to-end pipeline
- [Scaffold Splitting](scaffold_splitting.md) — Prevent data leakage
- [Model Evaluation](model_evaluation.md) — Evaluate performance

---

**Key Takeaway**: Understand your chemical space before training models! 🔬
