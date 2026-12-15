# Molecular Descriptors

Learn how to calculate molecular descriptors and fingerprints for QSAR modeling.

## Overview

Molecular descriptors are numerical features that characterize a molecule's structure and properties. ChemDiscoveryML provides tools to calculate a comprehensive set of descriptors and fingerprints from SMILES strings or RDKit molecule objects.

## DescriptorCalculator

The `DescriptorCalculator` class provides methods to calculate molecular descriptors and fingerprints.

### SMILES to Molecule

```python
from qsar_models.descriptors import DescriptorCalculator
from rdkit import Chem

# From SMILES string
mol = DescriptorCalculator.smiles_to_mol("CCO")  # Ethanol

# From RDKit molecule
mol = Chem.MolFromSmiles("CCO")
```

### Descriptor Calculation

Calculate a comprehensive set of molecular descriptors:

```python
from qsar_models.descriptors import DescriptorCalculator

molecules = [Chem.MolFromSmiles(smi) for smi in ["CCO", "c1ccccc1"]]

# Calculate descriptors
descriptors = DescriptorCalculator.calculate_descriptors(molecules)

print(descriptors.head())
# Output: DataFrame with columns:
#   MolWeight, LogP, HBD, HBA, RotBonds, RingCount, 
#   AromaticRings, TPSA, BertzCT, NumHeavyAtoms, ...
```

**Included Descriptors:**

| Descriptor | Description | Use Case |
|-----------|-------------|----------|
| `MolWeight` | Molecular weight | Drug-likeness (Lipinski) |
| `LogP` | Partition coefficient | Lipophilicity |
| `HBD` | Hydrogen bond donors | Drug-likeness |
| `HBA` | Hydrogen bond acceptors | Drug-likeness |
| `RotBonds` | Rotatable bonds | Flexibility |
| `TPSA` | Topological polar surface area | Membrane permeability |
| `RingCount` | Number of rings | Complexity |
| `AromaticRings` | Aromatic rings | Aromaticity |
| `BertzCT` | Complexity index | Molecular complexity |

### Fingerprint Generation

Generate molecular fingerprints for QSAR models:

```python
# Morgan fingerprints (default)
fps = DescriptorCalculator.calculate_fingerprints(
    molecules, 
    fingerprint_type="morgan",
    radius=2,
    nbits=2048
)
# Returns: (n_molecules, 2048) numpy array

# MACCS fingerprints
fps = DescriptorCalculator.calculate_fingerprints(
    molecules,
    fingerprint_type="maccs"
)
# Returns: (n_molecules, 167) numpy array

# Topological fingerprints
fps = DescriptorCalculator.calculate_fingerprints(
    molecules,
    fingerprint_type="topological"
)
```

**Fingerprint Types:**

| Type | Bits | Description |
|------|------|-------------|
| `morgan` | 2048 (default) | Circular fingerprints capturing local environments |
| `maccs` | 167 | MACCS structural keys |
| `topological` | Variable | Path-based topological fingerprints |

### Batch Processing

Process SMILES strings directly:

```python
smiles_list = ["CCO", "CC(C)O", "c1ccccc1", "CC(=O)O"]

# Calculate both descriptors and fingerprints
descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(
    smiles_list,
    fingerprint_type="morgan",
    include_descriptors=True
)

print(f"Descriptors shape: {descriptors.shape}")     # (4, 13)
print(f"Fingerprints shape: {fingerprints.shape}")   # (4, 2048)
```

### Lipinski Rule of Five

Check drug-likeness with Lipinski violations:

```python
mol = Chem.MolFromSmiles("CCO")

violations = DescriptorCalculator.lipinski_violations(mol)
# Returns: int (0-4 violations)

# A molecule is drug-like if it has ≤ 1 violation
if violations <= 1:
    print("Molecule is drug-like")
```

**Lipinski Rules:**

- Molecular Weight ≤ 500 Da
- LogP ≤ 5
- Hydrogen Bond Donors ≤ 5
- Hydrogen Bond Acceptors ≤ 10

## Practical Examples

### Example 1: Descriptor-based Filtering

```python
import pandas as pd
from qsar_models.descriptors import DescriptorCalculator

smiles_list = [...]  # Your molecules
descriptors = DescriptorCalculator.calculate_from_smiles(smiles_list)[0]

# Filter drug-like molecules
drug_like = descriptors[
    (descriptors['MolWeight'] < 500) &
    (descriptors['LogP'] < 5) &
    (descriptors['HBD'] <= 5) &
    (descriptors['HBA'] <= 10)
]

print(f"Drug-like molecules: {len(drug_like)}/{len(descriptors)}")
```

### Example 2: Fingerprint Comparison

```python
from sklearn.metrics.pairwise import cosine_similarity

# Generate Morgan fingerprints
fps = DescriptorCalculator.calculate_fingerprints(molecules)

# Calculate similarity between first two molecules
similarity = cosine_similarity([fps[0]], [fps[1]])[0, 0]
print(f"Similarity between mol 0 and 1: {similarity:.3f}")
```

### Example 3: Feature Engineering

```python
# Generate descriptors and fingerprints for model training
descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(
    smiles_list
)

# Combine for comprehensive feature set
import numpy as np
X = np.hstack([
    descriptors.values,
    fingerprints
])

# Now X contains both descriptors and fingerprints
# Use for model training
```

## Common Issues

### Invalid SMILES

```python
# Invalid SMILES returns None
mol = DescriptorCalculator.smiles_to_mol("INVALID_SMILES")
# mol is None, warning is printed
```

**Solution:** Validate SMILES before processing or handle None values:

```python
mols = [DescriptorCalculator.smiles_to_mol(smi) for smi in smiles_list]
valid_mols = [m for m in mols if m is not None]
```

### Fingerprint Dimension Mismatch

```python
# Different fingerprint sizes can cause issues in ML
fps_morgan = DescriptorCalculator.calculate_fingerprints(
    mols, fingerprint_type="morgan", nbits=2048
)  # (n, 2048)

fps_maccs = DescriptorCalculator.calculate_fingerprints(
    mols, fingerprint_type="maccs"
)  # (n, 167)
```

**Solution:** Use same fingerprint type and parameters for consistency.

## See Also

- [Scaffold Splitting](scaffold_splitting.md) — Split data properly
- [QSAR Training](qsar_training.md) — Train models with descriptors
- [Examples](../examples/quick_start.md) — Working code examples
