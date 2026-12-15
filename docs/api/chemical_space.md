# chemical_space_analysis API

API documentation for chemical space analysis and visualization.

## Overview

The `chemical_space_analysis` module provides:

- **DimensionalityReduction**: PCA, t-SNE, UMAP for visualization
- **ChemicalSpaceAnalyzer**: Diversity, clustering, outlier detection
- Tools to understand your molecular dataset

## DimensionalityReduction

```python
from chemical_space_analysis.space import DimensionalityReduction
```

### Methods

#### `pca(X, n_components=2)`

Principal Component Analysis for linear dimensionality reduction.

**Parameters:**
- `X` (np.ndarray): Feature matrix (n_samples × n_features)
- `n_components` (int): Number of dimensions to reduce to

**Returns:**
- `X_reduced` (np.ndarray): Reduced feature matrix (n_samples × n_components)
- `pca_model`: Fitted sklearn PCA object

**Example:**
```python
from chemical_space_analysis.space import DimensionalityReduction
import matplotlib.pyplot as plt

X_pca, pca_model = DimensionalityReduction.pca(X, n_components=2)

plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.6)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA Projection')
plt.show()
```

**Characteristics:**
- Fast and deterministic
- Linear transformation
- Interpretable components

#### `tsne(X, n_components=2, perplexity=30, learning_rate=200, n_iter=1000)`

t-Distributed Stochastic Neighbor Embedding for non-linear reduction.

**Parameters:**
- `X` (np.ndarray): Feature matrix
- `n_components` (int): Output dimensions
- `perplexity` (float): Balance of local vs global structure (5-50)
- `learning_rate` (float): Training speed (10-1000)
- `n_iter` (int): Number of iterations (250-1000)

**Returns:**
- `X_reduced` (np.ndarray): Reduced feature matrix
- `tsne_model`: Fitted sklearn TSNE object

**Example:**
```python
X_tsne, _ = DimensionalityReduction.tsne(X, n_components=2, perplexity=30)

# Color by activity
plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='RdYlGn', alpha=0.6)
plt.colorbar(label='Activity')
plt.show()
```

**Characteristics:**
- Reveals clusters
- Non-linear; better for non-linear data
- Slower for large datasets
- Non-deterministic

#### `umap(X, n_components=2, n_neighbors=15, min_dist=0.1)`

Uniform Manifold Approximation and Projection.

**Parameters:**
- `X` (np.ndarray): Feature matrix
- `n_components` (int): Output dimensions
- `n_neighbors` (int): Size of local neighborhood (5-50)
- `min_dist` (float): Minimum distance between points (0.0-0.99)

**Returns:**
- `X_reduced` (np.ndarray): Reduced feature matrix
- `umap_model`: Fitted UMAP object

**Example:**
```python
X_umap, _ = DimensionalityReduction.umap(X, n_components=2)

plt.scatter(X_umap[:, 0], X_umap[:, 1], c=y, cmap='viridis', alpha=0.6)
plt.title('UMAP: Molecular Space')
plt.show()
```

**Characteristics:**
- Fast for large datasets
- Preserves both local and global structure
- More flexible than PCA/t-SNE
- Distances have meaning

## ChemicalSpaceAnalyzer

```python
from chemical_space_analysis.space import ChemicalSpaceAnalyzer
```

### Methods

#### `diversity_analysis(X)`

Assess molecular diversity using pairwise distances.

**Parameters:**
- `X` (np.ndarray): Feature matrix (usually fingerprints)

**Returns:**
- `diversity` (dict): Contains:
  - `mean_distance`: Mean pairwise Tanimoto distance
  - `std_distance`: Standard deviation
  - `min_distance`: Minimum pairwise distance
  - `max_distance`: Maximum pairwise distance

**Example:**
```python
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)

print(f"Mean distance: {diversity['mean_distance']:.3f}")
print(f"Std distance:  {diversity['std_distance']:.3f}")

# Interpretation
if diversity['mean_distance'] < 0.3:
    print("⚠ Low diversity; dataset is clustered")
elif diversity['mean_distance'] > 0.7:
    print("✓ High diversity; well-scattered")
```

#### `clustering_analysis(X, n_clusters=5, method='kmeans')`

Perform clustering and identify groups.

**Parameters:**
- `X` (np.ndarray): Feature matrix
- `n_clusters` (int): Number of clusters to form
- `method` (str): Clustering algorithm ('kmeans' default)

**Returns:**
- `clustering` (dict): Contains:
  - `labels`: Cluster assignment per sample
  - `cluster_centers`: Center of each cluster
  - `cluster_sizes`: Number of samples per cluster
  - `inertia`: Within-cluster sum of squares

**Example:**
```python
clustering = ChemicalSpaceAnalyzer.clustering_analysis(X, n_clusters=5)

print(f"Cluster sizes: {clustering['cluster_sizes']}")

# Visualize
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], 
           c=clustering['labels'], cmap='tab10', alpha=0.6)
plt.title('Molecular Clusters')
plt.show()
```

#### `outlier_detection(X, contamination=0.05, method='isolation_forest')`

Identify outlier molecules.

**Parameters:**
- `X` (np.ndarray): Feature matrix
- `contamination` (float): Expected fraction of outliers (0.0-0.5)
- `method` (str): Algorithm ('isolation_forest' default)

**Returns:**
- `outliers` (np.ndarray): Boolean array; True = outlier
- `scores` (np.ndarray): Outlier scores (higher = more outlying)

**Example:**
```python
outliers, scores = ChemicalSpaceAnalyzer.outlier_detection(
    X, contamination=0.05
)

n_outliers = sum(outliers)
print(f"Found {n_outliers} outliers ({100*n_outliers/len(X):.1f}%)")

# Visualize
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
colors = ['red' if o else 'blue' for o in outliers]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.6)
plt.title('Outlier Detection')
plt.show()

# Remove outliers if desired
X_clean = X[~outliers]
```

#### `coverage_analysis(X_train, X_test)`

Assess whether test set is similar to training set.

**Parameters:**
- `X_train` (np.ndarray): Training feature matrix
- `X_test` (np.ndarray): Test feature matrix

**Returns:**
- `coverage` (dict): Contains:
  - `train_space_coverage`: Fraction of test diversity within train
  - `mean_distance_to_train`: Average distance from test to nearest train
  - `min_distance_to_train`: Minimum distance to training set
  - `max_distance_to_train`: Maximum distance to training set

**Example:**
```python
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X_train, X_test)

print(f"Coverage: {coverage['train_space_coverage']:.1%}")

if coverage['train_space_coverage'] < 0.3:
    print("⚠ Test set is very different from training")
    print("  Model performance will likely be worse")
else:
    print("✓ Test set is similar to training")
```

## Common Use Cases

### Pre-Training Analysis

```python
from chemical_space_analysis.space import DimensionalityReduction, ChemicalSpaceAnalyzer
import numpy as np

# 1. Load data
X = ...  # Fingerprints or descriptors
y = ...  # Activities
molecules = [...]  # RDKit molecules

# 2. Analyze diversity
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)
print(f"Dataset diversity: {diversity['mean_distance']:.3f}")

# 3. Cluster analysis
clustering = ChemicalSpaceAnalyzer.clustering_analysis(X, n_clusters=5)
print(f"Number of chemical series: {len(clustering['cluster_sizes'])}")

# 4. Detect outliers
outliers, _ = ChemicalSpaceAnalyzer.outlier_detection(X, contamination=0.05)
n_out = sum(outliers)

if n_out > 0:
    print(f"⚠ Found {n_out} outliers - consider removing")
    # Remove
    X = X[~outliers]
    y = y[~outliers]

# 5. Visualize
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
import matplotlib.pyplot as plt
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6)
plt.colorbar(label='Activity')
plt.show()
```

### Post-Split Coverage Check

```python
from scaffold_splitting.split_strategy import ScaffoldSplitter
from chemical_space_analysis.space import ChemicalSpaceAnalyzer

# Split data
(train_idx, y_train), (test_idx, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y=y, test_size=0.2
)

# Check coverage
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X[train_idx], X[test_idx])

print(f"Test coverage: {coverage['train_space_coverage']:.1%}")

if coverage['train_space_coverage'] < 0.5:
    print("⚠ Test molecules are significantly different")
    print("  Consider collecting more diverse training data")
```

## Visualization Workflow

```python
import matplotlib.pyplot as plt

# Prepare dimensionality reduction
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)
X_tsne, _ = DimensionalityReduction.tsne(X, n_components=2)

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 1. PCA by activity
scatter1 = axes[0, 0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
axes[0, 0].set_title('PCA by Activity')
plt.colorbar(scatter1, ax=axes[0, 0])

# 2. t-SNE by activity
scatter2 = axes[0, 1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='viridis')
axes[0, 1].set_title('t-SNE by Activity')
plt.colorbar(scatter2, ax=axes[0, 1])

# 3. Clustering
clustering = ChemicalSpaceAnalyzer.clustering_analysis(X, n_clusters=5)
axes[1, 0].scatter(X_pca[:, 0], X_pca[:, 1], c=clustering['labels'], cmap='tab10')
axes[1, 0].set_title(f'Clusters (k={len(clustering["cluster_sizes"])})')

# 4. Outliers
outliers, _ = ChemicalSpaceAnalyzer.outlier_detection(X)
colors = ['red' if o else 'blue' for o in outliers]
axes[1, 1].scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.6)
axes[1, 1].set_title('Outliers (red) vs Normal (blue)')

plt.tight_layout()
plt.show()
```

## See Also

- [Chemical Space Analysis Guide](../guide/chemical_space.md)
- [Scaffold Splitting API](scaffold_splitting.md)
- [Quick Start](../examples/quick_start.md)
- [Workflow Example](../examples/workflow.md)

---

**Key Concept**: Understand your chemical space before training models! 🔬
