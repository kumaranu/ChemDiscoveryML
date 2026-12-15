# Quick Start

Build your first QSAR model in 5 minutes.

## Installation

```bash
pip install -r requirements.txt
```

## Your First Model

### Step 1: Prepare Data

```python
from rdkit import Chem
import numpy as np

# Your molecules (SMILES strings) and activities
smiles_list = [
    "CCO", "CC(C)O", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
    "c1cccnc1", "Cc1cccnc1", "CCc1cccnc1"
]

# Activity/property values (e.g., IC50, pKa, LogP)
activity = np.array([1.5, 2.3, 3.1, 2.8, 2.9, 1.8, 2.1, 2.4])

# Convert to RDKit molecules
molecules = [Chem.MolFromSmiles(smi) for smi in smiles_list]
```

### Step 2: Generate Descriptors

```python
from qsar_models.descriptors import DescriptorCalculator

# Calculate molecular descriptors and fingerprints
descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(
    smiles_list,
    fingerprint_type="morgan"
)

print(f"Descriptors shape: {descriptors.shape}")     # (8, 13)
print(f"Fingerprints shape: {fingerprints.shape}")   # (8, 2048)

# Combine for model input
import numpy as np
X = np.hstack([descriptors.values, fingerprints])
y = activity
```

### Step 3: Split Data (Scaffold-Aware!)

```python
from scaffold_splitting.split_strategy import ScaffoldSplitter

# Split respecting molecular scaffolds
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules,
    y=y,
    test_size=0.3,
    random_state=42
)

print(f"Train set: {len(X_train)} samples")  # 5-6
print(f"Test set: {len(X_test)} samples")    # 2-3
```

### Step 4: Train Model

```python
from qsar_models.train import ModelFactory

# Train regression model
model = ModelFactory.train_regression(
    X_train, y_train,
    X_test=X_test, y_test=y_test,
    model_type="xgboost"
)

print("Model trained!")
```

### Step 5: Evaluate

```python
from model_evaluation.metrics import RegressionEvaluator

# Make predictions
predictions = model.predict(X_test)

# Evaluate
metrics = RegressionEvaluator.evaluate(y_test, predictions)

print(f"R² Score:  {metrics['R2']:.3f}")
print(f"RMSE:      {metrics['RMSE']:.3f}")
print(f"MAE:       {metrics['MAE']:.3f}")
```

## Full Example

```python
from rdkit import Chem
import numpy as np
from qsar_models.descriptors import DescriptorCalculator
from qsar_models.train import ModelFactory
from scaffold_splitting.split_strategy import ScaffoldSplitter
from model_evaluation.metrics import RegressionEvaluator

# 1. Data
smiles_list = [
    "CCO", "CC(C)O", "c1ccccc1", "Cc1ccccc1", "CCc1ccccc1",
    "c1cccnc1", "Cc1cccnc1", "CCc1cccnc1"
]
activity = np.array([1.5, 2.3, 3.1, 2.8, 2.9, 1.8, 2.1, 2.4])
molecules = [Chem.MolFromSmiles(smi) for smi in smiles_list]

# 2. Descriptors
descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(smiles_list)
X = np.hstack([descriptors.values, fingerprints])
y = activity

# 3. Split
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y=y, test_size=0.3
)

# 4. Train
model = ModelFactory.train_regression(X_train, y_train)

# 5. Evaluate
predictions = model.predict(X_test)
metrics = RegressionEvaluator.evaluate(y_test, predictions)
print(f"R²: {metrics['R2']:.3f}, RMSE: {metrics['RMSE']:.3f}")

# 6. Feature importance
importance = model.feature_importance()
print(importance.head())
```

## Cross-Validation

Add robust performance estimation:

```python
from cross_validation.strategies import CrossValidationStrategy

# Scaffold-aware k-fold CV
scaffolds = np.array([
    ScaffoldSplitter.get_scaffold(m) for m in molecules
])

cv_indices = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds, n_splits=3
)

# Score across folds
cv_results = CrossValidationStrategy.cross_validate_regression(
    model, X, y, cv_indices
)

print(cv_results)
# Shows R², RMSE for each fold
```

## Analyze Chemical Space

Visualize your data:

```python
from chemical_space_analysis.space import DimensionalityReduction, ChemicalSpaceAnalyzer

# Dimensionality reduction
X_pca, pca = DimensionalityReduction.pca(X, n_components=2)
X_tsne, tsne = DimensionalityReduction.tsne(X, n_components=2)

# Diversity analysis
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)
print(f"Mean pairwise distance: {diversity['mean_distance']:.3f}")

# Coverage analysis
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X_train, X_test)
print(f"Test coverage: {coverage['train_space_coverage']:.1%}")
```

## Save Your Model

```python
# Save for later use
model.save("my_qsar_model.pkl")

# Load
from qsar_models.train import QSARModel
loaded_model = QSARModel()
loaded_model.load("my_qsar_model.pkl")

# Use for prediction
new_predictions = loaded_model.predict(X_new)
```

## Next Steps

- Read the [User Guide](../guide/overview.md) for detailed documentation
- Explore [other examples](workflow.md)
- Check the [API Reference](../api/qsar_models.md)
- See [Contributing](../contributing.md) to add your own features

---

**Congratulations!** You've built your first QSAR model. 🎉
