# qsar_models API

API documentation for the QSAR models module.

## Overview

The `qsar_models` module provides:

- **DescriptorCalculator**: Calculate molecular descriptors and fingerprints
- **QSARModel**: Wrapper for trained QSAR models
- **ModelFactory**: Train and manage regression/classification models

## DescriptorCalculator

```python
from qsar_models.descriptors import DescriptorCalculator
```

### Methods

#### `calculate_from_smiles(smiles_list, fingerprint_type="morgan")`

Calculate molecular descriptors and fingerprints from SMILES strings.

**Parameters:**
- `smiles_list` (List[str]): List of SMILES strings
- `fingerprint_type` (str): Type of fingerprint
  - `"morgan"` (default): Morgan fingerprints (2048-bit)
  - `"maccs"`: MACCS keys (167-bit)
  - `"topological"`: Topological fingerprints (2048-bit)

**Returns:**
- `descriptors` (pd.DataFrame): Molecular descriptors (13 columns)
- `fingerprints` (np.ndarray): Fingerprint matrix (n_samples × n_features)

**Example:**
```python
descriptors_df, fingerprints = DescriptorCalculator.calculate_from_smiles(
    ["CCO", "c1ccccc1", "CC(C)O"],
    fingerprint_type="morgan"
)
```

#### `calculate_fingerprints(molecules, fingerprint_type="morgan")`

Calculate only fingerprints from RDKit molecules.

**Parameters:**
- `molecules` (List[Mol]): List of RDKit Mol objects
- `fingerprint_type` (str): Fingerprint type (see above)

**Returns:**
- `fingerprints` (np.ndarray): Fingerprint matrix

#### `calculate_descriptors(molecules)`

Calculate molecular descriptors from RDKit molecules.

**Parameters:**
- `molecules` (List[Mol]): List of RDKit Mol objects

**Returns:**
- `descriptors` (pd.DataFrame): Descriptors DataFrame

**Descriptor columns:**
- MolWeight: Molecular weight
- LogP: Partition coefficient
- HBA: Hydrogen bond acceptors
- HBD: Hydrogen bond donors
- RotBonds: Rotatable bonds
- AromaticRings: Number of aromatic rings
- RingCount: Total number of rings
- FractionCSP3: Fraction sp³ carbons
- TPSA: Topological polar surface area
- Density: Molecular density
- Complexity: Topological complexity
- NHOHCount: N-H and O-H count
- NOCount: N and O count

### Exceptions

- `ValueError`: If SMILES is invalid or molecule cannot be processed

## QSARModel

```python
from qsar_models.train import QSARModel
```

Wrapper for trained QSAR models.

### Methods

#### `save(filepath)`

Save trained model to disk.

**Parameters:**
- `filepath` (str): Path to save model (`.pkl`)

#### `load(filepath)`

Load previously trained model from disk.

**Parameters:**
- `filepath` (str): Path to model file

#### `predict(X)`

Make predictions on new data.

**Parameters:**
- `X` (np.ndarray): Feature matrix (n_samples × n_features)

**Returns:**
- `predictions` (np.ndarray): Predicted values

#### `predict_proba(X)`

Predict class probabilities (classification only).

**Parameters:**
- `X` (np.ndarray): Feature matrix

**Returns:**
- `probabilities` (np.ndarray): Shape (n_samples, n_classes)

#### `feature_importance()`

Get feature importance scores.

**Returns:**
- `importance_df` (pd.DataFrame): Columns ['feature', 'importance']

## ModelFactory

```python
from qsar_models.train import ModelFactory
```

Factory for creating and training QSAR models.

### Methods

#### `train_regression(X_train, y_train, X_test=None, y_test=None, model_type="xgboost", hyperparameters=None, verbose=False)`

Train a regression model.

**Parameters:**
- `X_train` (np.ndarray): Training feature matrix
- `y_train` (np.ndarray): Training target values
- `X_test` (np.ndarray, optional): Test feature matrix
- `y_test` (np.ndarray, optional): Test target values
- `model_type` (str): Model algorithm
  - `"xgboost"`: XGBoost (default, best performance)
  - `"random_forest"`: Random Forest
  - `"linear"`: Ridge/Lasso regression
- `hyperparameters` (dict, optional): Custom hyperparameters
- `verbose` (bool): Print training progress

**Returns:**
- `model` (QSARModel): Trained model

**Example:**
```python
model = ModelFactory.train_regression(
    X_train, y_train,
    X_test=X_test, y_test=y_test,
    model_type="xgboost"
)
```

#### `train_classification(X_train, y_train, X_test=None, y_test=None, model_type="xgboost", hyperparameters=None, verbose=False)`

Train a classification model.

**Parameters:**
- Same as `train_regression`, but y values are class labels (0, 1, ...)

**Returns:**
- `model` (QSARModel): Trained classification model

## Common Use Cases

### Train and Predict

```python
from qsar_models.train import ModelFactory, QSARModel
from qsar_models.descriptors import DescriptorCalculator

# 1. Prepare features
descriptors, fps = DescriptorCalculator.calculate_from_smiles(smiles_list)
X = np.hstack([descriptors.values, fps])

# 2. Train
model = ModelFactory.train_regression(X_train, y_train, model_type="xgboost")

# 3. Predict
predictions = model.predict(X_test)

# 4. Save
model.save("trained_model.pkl")

# 5. Load and use later
loaded_model = QSARModel()
loaded_model.load("trained_model.pkl")
new_predictions = loaded_model.predict(X_new)
```

### Compare Model Types

```python
results = {}
for model_type in ["linear", "random_forest", "xgboost"]:
    model = ModelFactory.train_regression(
        X_train, y_train,
        X_test=X_test, y_test=y_test,
        model_type=model_type
    )
    pred = model.predict(X_test)
    r2 = compute_r2(y_test, pred)
    results[model_type] = r2
```

---

See [QSAR Training Guide](../guide/qsar_training.md) for detailed examples.
