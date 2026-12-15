# scaffold_splitting API

API documentation for the scaffold-based splitting module.

## Overview

The `scaffold_splitting` module provides:

- **ScaffoldSplitter**: Split datasets by Murcko scaffold
- Prevents data leakage in train/test splits
- Supports multiple splitting strategies

## ScaffoldSplitter

```python
from scaffold_splitting.split_strategy import ScaffoldSplitter
```

### Methods

#### `get_scaffold(mol)`

Extract the Murcko scaffold from a molecule.

**Parameters:**
- `mol` (Mol): RDKit Mol object

**Returns:**
- `scaffold` (str): SMILES string of the scaffold (or None if invalid)

**Example:**
```python
from rdkit import Chem
from scaffold_splitting.split_strategy import ScaffoldSplitter

mol = Chem.MolFromSmiles("CCc1ccc(O)cc1")
scaffold = ScaffoldSplitter.get_scaffold(mol)
# Returns: "O[*:1]" (benzene core with hydroxyl)
```

#### `get_scaffold_groups(molecules)`

Group molecules by their Murcko scaffold.

**Parameters:**
- `molecules` (List[Mol]): List of RDKit Mol objects

**Returns:**
- `scaffold_groups` (dict): {scaffold_SMILES: count}

**Example:**
```python
groups = ScaffoldSplitter.get_scaffold_groups(molecules)
# Returns: {"c1ccccc1": 15, "c1ccc(O)cc1": 8, ...}
```

#### `split_by_scaffold(molecules, y=None, test_size=0.2, random_state=None)`

Split molecules scaffold-aware into train/test sets.

**Parameters:**
- `molecules` (List[Mol]): List of RDKit Mol objects
- `y` (np.ndarray, optional): Target values to split along with molecules
- `test_size` (float): Fraction for test set (0.0-1.0)
- `random_state` (int, optional): Random seed for reproducibility

**Returns:**
- If `y` is None: `(X_train_indices, X_test_indices)`
- If `y` provided: `((X_train_indices, y_train), (X_test_indices, y_test))`

**Example:**
```python
(train_idx, y_train), (test_idx, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules,
    y=activity,
    test_size=0.2,
    random_state=42
)

X_train = X[train_idx]
X_test = X[test_idx]
```

#### `time_series_split(n_samples, test_periods, n_periods)`

Split respecting temporal order (for time-ordered data).

**Parameters:**
- `n_samples` (int): Total number of samples
- `test_periods` (int): Number of periods for test set
- `n_periods` (int): Total number of periods

**Returns:**
- `cv_indices` (List[Tuple]): List of (train_idx, test_idx) for each fold

**Example:**
```python
# Data from 4 time periods; test on last period
cv_indices = ScaffoldSplitter.time_series_split(
    n_samples=100,
    test_periods=1,
    n_periods=4
)

for train_idx, test_idx in cv_indices:
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    # Train and evaluate
```

#### `group_split(groups, n_splits=3)`

Split by pre-defined groups (e.g., compound series, assay batches).

**Parameters:**
- `groups` (np.ndarray): Array of group labels for each sample
- `n_splits` (int): Number of CV folds

**Returns:**
- `cv_indices` (List[Tuple]): List of (train_idx, test_idx) for each fold

**Example:**
```python
# Compounds belong to different discovery series
groups = np.array(["series_A", "series_A", "series_B", "series_B", "series_C"])

cv_indices = ScaffoldSplitter.group_split(groups, n_splits=2)
# Fold 1: Train on series_A/B, test on series_C
# Fold 2: Train on series_A/C, test on series_B
```

## Common Use Cases

### Train/Test Split

```python
from rdkit import Chem
from scaffold_splitting.split_strategy import ScaffoldSplitter

molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
activities = np.array([...])

# Standard 80/20 split
(X_train_idx, y_train), (X_test_idx, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules,
    y=activities,
    test_size=0.2
)

X_train = X[X_train_idx]
X_test = X[X_test_idx]
```

### Cross-Validation

Combine with cross_validation module:

```python
from cross_validation.strategies import CrossValidationStrategy

scaffolds = np.array([
    ScaffoldSplitter.get_scaffold(m) for m in molecules
])

cv_indices = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds, n_splits=5
)
```

### Inspect Scaffold Distribution

```python
groups = ScaffoldSplitter.get_scaffold_groups(molecules)

for scaffold, count in sorted(groups.items(), key=lambda x: -x[1])[:10]:
    print(f"{scaffold}: {count} molecules")
```

## Properties

### Murcko Scaffold Characteristics

- **Core structure only**: Removes all side chains
- **Preserves rings**: Keeps ring systems and aromaticity
- **Generic**: Replaces atom types with connection points
- **Deterministic**: Same molecule always gives same scaffold

**Examples:**

| Molecule | Scaffold |
|----------|----------|
| Paracetamol: `CC(=O)Nc1ccc(O)cc1` | Benzene: `c1ccc([*])cc1` |
| Ibuprofen: `CC(C)Cc1ccc(cc1)C(C)C(=O)O` | Benzene: `c1ccc([*])cc1` |
| Caffeine: `CN1C=NC2=C1C(=O)N(C(=O)N2C)C` | Purine: Fused ring system |

## Error Handling

```python
from rdkit import Chem
from scaffold_splitting.split_strategy import ScaffoldSplitter

mol = Chem.MolFromSmiles("invalid")  # Invalid SMILES
if mol is not None:
    scaffold = ScaffoldSplitter.get_scaffold(mol)
else:
    print("Invalid SMILES")
```

## See Also

- [Scaffold Splitting Guide](../guide/scaffold_splitting.md)
- [Cross-Validation API](cross_validation.md)
- [Quick Start](../examples/quick_start.md)

---

**Key Concept**: Use scaffold-aware splitting to prevent data leakage! 🎯
