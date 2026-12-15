# cross_validation API

API documentation for cross-validation strategies.

## Overview

The `cross_validation` module provides:

- **CrossValidationStrategy**: k-fold, stratified, and time-series CV
- **ModelScorer**: Train and score models across CV folds
- Support for regression and classification

## CrossValidationStrategy

```python
from cross_validation.strategies import CrossValidationStrategy
```

### Methods

#### `scaffold_kfold_indices(scaffolds, n_splits=5, random_state=None)`

Generate scaffold-aware k-fold indices for cross-validation.

**Parameters:**
- `scaffolds` (np.ndarray): Array of scaffold SMILES (one per sample)
- `n_splits` (int): Number of folds (default 5)
- `random_state` (int, optional): Random seed

**Returns:**
- `cv_indices` (List[Tuple]): List of (train_indices, test_indices)

**Example:**
```python
import numpy as np
from scaffold_splitting.split_strategy import ScaffoldSplitter
from cross_validation.strategies import CrossValidationStrategy

# Get scaffold for each molecule
scaffolds = np.array([
    ScaffoldSplitter.get_scaffold(m) for m in molecules
])

# Generate CV folds
cv_indices = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds, n_splits=5
)

# Use folds
for fold_num, (train_idx, test_idx) in enumerate(cv_indices, 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"Fold {fold_num}: Train {len(train_idx)}, Test {len(test_idx)}")
```

#### `stratified_kfold(y, n_splits=5, random_state=None)`

Generate stratified k-fold indices (maintains class distribution).

**Parameters:**
- `y` (np.ndarray): Target values (class labels for classification)
- `n_splits` (int): Number of folds
- `random_state` (int, optional): Random seed

**Returns:**
- `cv_indices` (List[Tuple]): List of (train_indices, test_indices)

**Example:**
```python
# Binary classification: 0=inactive, 1=active
y = np.array([0, 1, 0, 1, 1, 0, 0, 1])

cv_indices = CrossValidationStrategy.stratified_kfold(y, n_splits=5)

# Each fold has same class ratio as full dataset
for train_idx, test_idx in cv_indices:
    print(f"Train class ratio: {y[train_idx].sum() / len(train_idx):.2f}")
    # All folds have similar ratio
```

#### `time_series_kfold(n_samples, n_splits=3)`

Generate time-series-aware k-fold indices.

**Parameters:**
- `n_samples` (int): Total number of samples
- `n_splits` (int): Number of folds

**Returns:**
- `cv_indices` (List[Tuple]): List of (train_indices, test_indices)

**Note**: Each fold uses earlier samples for training, later for testing.

**Example:**
```python
cv_indices = CrossValidationStrategy.time_series_kfold(
    n_samples=100,
    n_splits=3
)

# Output (approximate):
# Fold 1: Train [0-50], Test [51-67]
# Fold 2: Train [0-67], Test [68-84]
# Fold 3: Train [0-84], Test [85-100]
```

#### `cross_validate_regression(model, X, y, cv_indices, model_kwargs=None)`

Perform cross-validation for regression models.

**Parameters:**
- `model`: Model or ModelFactory class with `train_regression` method
- `X` (np.ndarray): Feature matrix
- `y` (np.ndarray): Target values
- `cv_indices` (List[Tuple]): CV folds from one of the index methods
- `model_kwargs` (dict, optional): Arguments to pass to ModelFactory

**Returns:**
- `cv_results` (dict): Contains:
  - `R2`: List of R² scores per fold
  - `RMSE`: List of RMSE values per fold
  - `MAE`: List of MAE values per fold
  - `mean_R2`: Mean cross-validation R²
  - `std_R2`: Standard deviation of R²
  - `mean_RMSE`, `std_RMSE`, `mean_MAE`, `std_MAE`

**Example:**
```python
from qsar_models.train import ModelFactory
from cross_validation.strategies import CrossValidationStrategy

cv_results = CrossValidationStrategy.cross_validate_regression(
    ModelFactory,
    X, y,
    cv_indices,
    model_kwargs={'model_type': 'xgboost'}
)

print(f"Q² = {cv_results['mean_R2']:.3f} ± {cv_results['std_R2']:.3f}")
```

#### `cross_validate_classification(model, X, y, cv_indices, model_kwargs=None)`

Perform cross-validation for classification models.

**Parameters:**
- Same as `cross_validate_regression`
- `y` should contain class labels (0, 1, ...)

**Returns:**
- `cv_results` (dict): Contains:
  - `AUC_ROC`: List of AUC-ROC per fold
  - `Sensitivity`: List of sensitivities
  - `Specificity`: List of specificities
  - `BEDROC`: List of BEDROC scores
  - `mean_AUC_ROC`, `std_AUC_ROC`, etc.

## ModelScorer

```python
from cross_validation.strategies import ModelScorer
```

Manual model training and scoring.

### Methods

#### `score_model(model, X_test, y_test, task='regression')`

Score a trained model on test data.

**Parameters:**
- `model`: Trained model with `predict()` method
- `X_test` (np.ndarray): Test feature matrix
- `y_test` (np.ndarray): Test target values
- `task` (str): `'regression'` or `'classification'`

**Returns:**
- `scores` (dict): Metric dictionary

**Example:**
```python
from cross_validation.strategies import ModelScorer

predictions = model.predict(X_test)
scores = ModelScorer.score_model(
    model, X_test, y_test,
    task='regression'
)

print(f"R² = {scores['R2']:.3f}")
```

## Common Use Cases

### Standard 5-Fold Cross-Validation

```python
from cross_validation.strategies import CrossValidationStrategy
from qsar_models.train import ModelFactory

cv_indices = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds, n_splits=5, random_state=42
)

cv_results = CrossValidationStrategy.cross_validate_regression(
    ModelFactory, X, y, cv_indices,
    model_kwargs={'model_type': 'xgboost'}
)

# Report results
print(f"Mean R²: {cv_results['mean_R2']:.3f}")
print(f"Std R²:  {cv_results['std_R2']:.3f}")

# Check individual folds
for fold, (r2, rmse) in enumerate(zip(cv_results['R2'], cv_results['RMSE']), 1):
    print(f"Fold {fold}: R² = {r2:.3f}, RMSE = {rmse:.3f}")
```

### Classification with Stratification

```python
from cross_validation.strategies import CrossValidationStrategy
from qsar_models.train import ModelFactory

y_binary = np.array([0, 1, 1, 0, 1] * 20)  # 50 compounds

cv_indices = CrossValidationStrategy.stratified_kfold(y_binary, n_splits=5)

cv_results = CrossValidationStrategy.cross_validate_classification(
    ModelFactory, X, y_binary, cv_indices,
    model_kwargs={'model_type': 'xgboost'}
)

print(f"Mean AUC-ROC: {cv_results['mean_AUC_ROC']:.3f}")
```

### Nested Cross-Validation (Hyperparameter Tuning)

```python
# Outer CV: Final evaluation
outer_cv = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds, n_splits=5
)

results = []
for train_idx, test_idx in outer_cv:
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Inner CV: Hyperparameter tuning
    inner_cv = CrossValidationStrategy.scaffold_kfold_indices(
        scaffolds[train_idx], n_splits=5
    )
    
    # Try different hyperparameters, select best
    best_score = -np.inf
    for learning_rate in [0.05, 0.1, 0.2]:
        cv_results = CrossValidationStrategy.cross_validate_regression(
            ModelFactory, X_train, y_train, inner_cv,
            model_kwargs={'model_type': 'xgboost', 'learning_rate': learning_rate}
        )
        if cv_results['mean_R2'] > best_score:
            best_score = cv_results['mean_R2']
            best_lr = learning_rate
    
    # Train final model with best hyperparameters
    final_model = ModelFactory.train_regression(
        X_train, y_train,
        model_type='xgboost',
        hyperparameters={'learning_rate': best_lr}
    )
    
    # Evaluate on outer fold
    test_score = final_model.predict(X_test)
    results.append(test_score)

print(f"Nested CV score: {np.mean(results):.3f}")
```

## Interpretation Guide

### CV Results

```python
cv_results = {
    'R2': [0.72, 0.68, 0.75, 0.70, 0.73],
    'mean_R2': 0.716,
    'std_R2': 0.023
}

# mean_R2 = 0.716: Expected performance on new data
# std_R2 = 0.023: Low variance = consistent model (good)
```

| Std R² | Interpretation |
|--------|-----------------|
| < 0.03 | Excellent consistency |
| 0.03-0.07 | Good consistency |
| 0.07-0.15 | Moderate (consider more data) |
| > 0.15 | High variance (unstable model) |

## See Also

- [Cross-Validation Guide](../guide/cross_validation.md)
- [Scaffold Splitting API](scaffold_splitting.md)
- [Model Evaluation API](model_evaluation.md)
- [Quick Start](../examples/quick_start.md)

---

**Key Concept**: Use cross-validation for realistic model performance! 📊
