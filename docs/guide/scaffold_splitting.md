# Scaffold Splitting

Prevent data leakage with scaffold-aware train/test splits.

## Motivation

**Random splitting is dangerous for chemistry!**

If you randomly split molecules into train and test sets, structurally similar compounds might appear in both sets. This causes data leakage—your model appears to perform better than it really does because it has "seen" similar molecules during training.

Scaffold-aware splitting groups molecules by their core structure (Murcko scaffold) and splits at the group level, ensuring test molecules are truly novel.

## Concept: Murcko Scaffolds

The **Murcko scaffold** is the core ring system of a molecule, with side chains removed.

Example:

```
Paracetamol (acetaminophen)
  CC(=O)Nc1ccc(O)cc1  → Scaffold: c1ccc(*)cc1 (benzene core)

Ibuprofen
  CC(C)Cc1ccc(cc1)C(C)C(=O)O  → Scaffold: c1ccc(*)cc1 (benzene core)
```

Both share the same benzene scaffold → they go together in train or test, not split.

## Basic Usage

### Split by Scaffold

```python
from scaffold_splitting.split_strategy import ScaffoldSplitter
from rdkit import Chem

# Your molecules
smiles = ["CCO", "c1ccccc1", "Cc1ccccc1", "CC(=O)O"]
molecules = [Chem.MolFromSmiles(s) for s in smiles]
activities = [1.5, 2.3, 2.1, 1.8]

# Split by scaffold
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules,
    y=np.array(activities),
    test_size=0.3,
    random_state=42
)
```

### Inspect Scaffolds

```python
# See what scaffolds are in your dataset
scaffold_counts = ScaffoldSplitter.get_scaffold_groups(molecules)

for scaffold, count in scaffold_counts.items():
    print(f"{scaffold}: {count} molecules")

# Output:
# [*]Cc1ccccc1: 1  (benzene with methyl)
# [*]c1ccccc1: 2    (benzene)
# C: 1              (single carbon)
```

## Advanced Usage

### Time-Series Splitting

For time-ordered data (e.g., experiments over time), use time-series splitting:

```python
# Data collected over 4 time periods
times = np.array([1, 1, 2, 2, 3, 3, 4, 4])  # period
X_data = ...
y_data = ...

# Split respecting temporal order
# Train: periods 1-3, Test: period 4
cv_indices = ScaffoldSplitter.time_series_split(
    n_samples=len(X_data),
    test_periods=1,  # Last 1 period as test
    n_periods=4
)

for train_idx, test_idx in cv_indices:
    X_train, X_test = X_data[train_idx], X_data[test_idx]
    y_train, y_test = y_data[train_idx], y_data[test_idx]
    # Train and evaluate
```

### Group-Based Splitting

For samples grouped by assay, experiment, or compound set:

```python
# Your molecules belong to different compound series
groups = np.array([
    "series_A", "series_A", "series_B", "series_B",
    "series_C", "series_C"
])

X_data = ...
y_data = ...

# Split by group (each group is kept intact)
cv_indices = ScaffoldSplitter.group_split(
    groups, n_splits=3
)

for train_idx, test_idx in cv_indices:
    X_train, X_test = X_data[train_idx], X_data[test_idx]
    y_train, y_test = y_data[train_idx], y_data[test_idx]
```

## Why It Matters: An Example

### Without Scaffold Splitting (Bad)

```python
# Random split on benzene derivatives
molecules = [
    Chem.MolFromSmiles("c1ccccc1O"),      # phenol
    Chem.MolFromSmiles("c1ccccc1N"),      # aniline
    Chem.MolFromSmiles("c1ccccc1F"),      # fluorobenzene
    Chem.MolFromSmiles("c1ccccc1Cl"),     # chlorobenzene
]

# Random split (BAD)
train = [0, 1]  # phenol, aniline
test = [2, 3]   # fluorobenzene, chlorobenzene
```

**Problem**: All are benzene derivatives. Training on phenol/aniline makes it easy to predict fluorobenzene—they're similar. Reported R² might be 0.95, but it's misleading.

### With Scaffold Splitting (Good)

```python
# Scaffold-aware split
# All share benzene scaffold
# ScaffoldSplitter keeps scaffolds intact
train_scaffolds = ["benzene"]
test_scaffolds = ["benzene"]  # Different specific molecules
```

**Result**: The model must predict properties for structurally similar molecules it hasn't seen before. Reported R² of 0.70 is more realistic.

## Practical Tips

### 1. Check Scaffold Distribution

```python
from collections import Counter

scaffolds = [ScaffoldSplitter.get_scaffold(m) for m in molecules]
distribution = Counter(scaffolds)

print(f"Number of unique scaffolds: {len(distribution)}")
print(f"Largest scaffold group: {max(distribution.values())} molecules")

# If one scaffold dominates, consider alternative splitting strategies
```

### 2. Validate Train/Test Separation

```python
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y=activities, test_size=0.3
)

train_scaffolds = set(ScaffoldSplitter.get_scaffold(m) for m in molecules[:len(X_train)])
test_scaffolds = set(ScaffoldSplitter.get_scaffold(m) for m in molecules[len(X_train):])

# Verify no overlap
overlap = train_scaffolds & test_scaffolds
print(f"Overlapping scaffolds: {len(overlap)}")  # Should be 0
```

### 3. Handle Imbalanced Datasets

If some scaffolds are much larger than others:

```python
# Option 1: Use stratification to balance classes
# (Covered in cross-validation section)

# Option 2: Use smaller test_size to prevent small scaffolds in test
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y=activities, test_size=0.2  # Smaller test
)
```

## Common Issues

### Issue: "All test samples have same scaffold"

```
Problem: Your dataset has few scaffolds; splitting creates homogeneous test set.
Solution: Use smaller test_size or accept that similar molecules will be tested.
```

### Issue: "Test set is too small"

```
Problem: Most scaffolds have only 1-2 molecules; test set becomes tiny.
Solution: Use test_size >= 0.1; consider hierarchical splitting.
```

## Comparison with Random Splitting

| Aspect | Random Splitting | Scaffold-Aware |
|--------|-----------------|-----------------|
| **Training data leakage** | High (similar molecules in both sets) | None |
| **Realistic performance** | Overestimated R² | Accurate R² |
| **Complexity** | Simple | More complex |
| **Recommended for** | Benchmarking (with caution) | Real-world QSAR |
| **Paper-ready** | ❌ Rarely accepted | ✅ Industry standard |

## See Also

- [Cross-Validation Strategies](cross_validation.md) — Combine with k-fold CV for robust evaluation
- [Quick Start](../examples/quick_start.md) — Full example with scaffold splitting
- [Integration Guide](../INTEGRATION_GUIDE.md) — Use in full QSAR pipelines

---

**Key Takeaway**: Always use scaffold-aware splitting to report realistic model performance! 🎯
