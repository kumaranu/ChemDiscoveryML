# Cross-Validation

Robust model evaluation with k-fold and scaffold-aware strategies.

## Motivation

**Never trust a single train/test split.**

Cross-validation estimates how well your model generalizes by training and evaluating on multiple different splits of the data. This gives you a distribution of performance metrics, not just a single number.

ChemDiscoveryML provides specialized cross-validation for QSAR:
- **Scaffold-aware k-fold**: Respects molecular scaffolds
- **Stratified k-fold**: Maintains class distribution (classification)
- **Time-series split**: For temporal data

## Concept: k-Fold Cross-Validation

Divide your data into k folds (default k=5):

```
Original data: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

5-fold split:
  Fold 1: Train [2,3,4,5,6,7,8,9,10],  Test [1]
  Fold 2: Train [1,3,4,5,6,7,8,9,10],  Test [2]
  Fold 3: Train [1,2,4,5,6,7,8,9,10],  Test [3]
  Fold 4: Train [1,2,3,5,6,7,8,9,10],  Test [4]
  Fold 5: Train [1,2,3,4,6,7,8,9,10],  Test [5]

Average performance across all folds = cross-validation score (Q²)
```

## Basic Usage

### Scaffold-Aware k-Fold

```python
from scaffold_splitting.split_strategy import ScaffoldSplitter
from cross_validation.strategies import CrossValidationStrategy
from qsar_models.train import ModelFactory
import numpy as np

# Your data
X = ...  # (n_samples, n_features)
y = ...  # (n_samples,)
molecules = [...]  # RDKit molecules

# Get scaffold-aware CV indices
scaffolds = np.array([
    ScaffoldSplitter.get_scaffold(m) for m in molecules
])

cv_indices = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds, n_splits=5, random_state=42
)

# Train and evaluate across all folds
cv_results = CrossValidationStrategy.cross_validate_regression(
    model=ModelFactory,  # or pre-trained model
    X=X, y=y,
    cv_indices=cv_indices,
    model_kwargs={"model_type": "xgboost"}  # Pass to ModelFactory.train_regression
)

print(cv_results)
# Output:
# {'R2': [0.72, 0.68, 0.75, 0.70, 0.73],
#  'RMSE': [0.45, 0.48, 0.42, 0.46, 0.44],
#  'MAE': [0.35, 0.38, 0.33, 0.36, 0.34],
#  'mean_R2': 0.716, 'std_R2': 0.023}
```

### Stratified k-Fold (Classification)

For binary/multi-class classification, maintain class balance:

```python
# Binary classification: active (1) vs inactive (0)
y_classes = np.array([0, 1, 0, 1, 1, 0, 0, 1])

# Each fold has same class distribution as full dataset
cv_indices = CrossValidationStrategy.stratified_kfold(
    y_classes, n_splits=5, random_state=42
)

# Use for cross-validation
cv_results = CrossValidationStrategy.cross_validate_classification(
    model=model,
    X=X, y=y_classes,
    cv_indices=cv_indices
)
```

### Time-Series Cross-Validation

For temporal or ordered data:

```python
# Data collected over time
time_periods = np.array([1, 1, 2, 2, 3, 3, 4, 4])

cv_indices = CrossValidationStrategy.time_series_kfold(
    n_samples=len(X),
    n_splits=3
)

# Output: 
# Fold 1: Train [0,1,2,3], Test [4,5]
# Fold 2: Train [0,1,2,3,4,5], Test [6,7]
```

## Understanding Results

### Example Output

```python
cv_results = {
    'R2': [0.72, 0.68, 0.75, 0.70, 0.73],
    'RMSE': [0.45, 0.48, 0.42, 0.46, 0.44],
    'MAE': [0.35, 0.38, 0.33, 0.36, 0.34],
    'mean_R2': 0.716,
    'std_R2': 0.023,
    'mean_RMSE': 0.45,
    'std_RMSE': 0.028
}
```

**Interpretation**:
- **mean_R2 = 0.716**: Average performance across folds. Expected performance on new data.
- **std_R2 = 0.023**: Standard deviation. Low std = consistent model; high std = unstable.
- **Individual folds**: Check for outliers (e.g., one fold with R2=0.50 while others are 0.70+).

### Good vs Bad CV Results

| Metric | Good | Bad |
|--------|------|-----|
| Mean R² | 0.70+ | < 0.50 |
| Std R² | Low (<0.05) | High (>0.10) |
| Consistency | All folds similar | Big variation |
| Mean vs test R² | Similar | Huge gap |

## Advanced: Custom Cross-Validation

### Nested Cross-Validation

For hyperparameter tuning (avoid optimistic bias):

```python
from cross_validation.strategies import CrossValidationStrategy

X, y = ...
molecules = [...]

# Get outer CV folds (for final evaluation)
scaffolds = np.array([ScaffoldSplitter.get_scaffold(m) for m in molecules])
outer_cv = CrossValidationStrategy.scaffold_kfold_indices(scaffolds, n_splits=5)

# For each outer fold:
all_results = []
for train_idx, test_idx in outer_cv:
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Hyperparameter tuning on inner CV (5-fold)
    inner_cv = CrossValidationStrategy.scaffold_kfold_indices(
        scaffolds[train_idx], n_splits=5
    )
    
    # Try different hyperparameters, select best from inner CV
    best_model = tune_hyperparameters(X_train, y_train, inner_cv)
    
    # Evaluate on outer test fold
    score = best_model.score(X_test, y_test)
    all_results.append(score)

print(f"Nested CV score: {np.mean(all_results):.3f} ± {np.std(all_results):.3f}")
```

### Leave-One-Out Cross-Validation

For very small datasets:

```python
cv_indices = []
for i in range(len(X)):
    train_idx = np.arange(len(X)) != i
    test_idx = np.array([i])
    cv_indices.append((np.where(train_idx)[0], test_idx))

# LOOCV: n folds = n samples
cv_results = CrossValidationStrategy.cross_validate_regression(
    model, X, y, cv_indices
)
```

## Common Issues

### Issue: CV Results Show High Variance

```
Problem: Some folds perform much better than others (e.g., R² = 0.80 then 0.50)
Causes: 
  - Small dataset (< 50 samples)
  - Imbalanced classes
  - Some folds have unusual molecules
Solutions:
  - Use stratification to balance classes
  - Increase n_splits (but fewer samples per fold)
  - Add more data
  - Inspect outlier folds and remove problematic molecules
```

### Issue: CV Score Much Lower Than Test Score

```
Problem: Cross-validation R² = 0.60, but test-set R² = 0.85
Cause: Overfitting to test set during model selection
Solution:
  - Use nested CV for hyperparameter tuning
  - Report CV score, not test-set score
  - Report both; indicate that test score is likely optimistic
```

### Issue: CV Takes Too Long

```
Problem: Cross-validation with 10 folds takes forever
Solution:
  - Reduce n_splits (use 3-5 instead of 10)
  - Use faster model (Linear instead of XGBoost)
  - Parallelize with n_jobs parameter (if available)
  - Reduce dataset size (sample if > 1000 molecules)
```

## Practical Recommendations

### For Publications

```python
# Standard: 5-fold scaffold-aware CV
scaffolds = np.array([ScaffoldSplitter.get_scaffold(m) for m in molecules])
cv_indices = CrossValidationStrategy.scaffold_kfold_indices(scaffolds, n_splits=5)
cv_results = CrossValidationStrategy.cross_validate_regression(model, X, y, cv_indices)

# Report mean ± std
print(f"Q² = {cv_results['mean_R2']:.3f} ± {cv_results['std_R2']:.3f}")
print(f"RMSE = {cv_results['mean_RMSE']:.3f} ± {cv_results['std_RMSE']:.3f}")
```

### For Classification Problems

```python
# Stratified k-fold for class balance
cv_indices = CrossValidationStrategy.stratified_kfold(y, n_splits=5)
cv_results = CrossValidationStrategy.cross_validate_classification(
    model, X, y, cv_indices
)

# Report AUC-ROC, not accuracy
print(f"AUC-ROC = {cv_results['mean_AUC_ROC']:.3f}")
```

### For Small Datasets (N < 50)

```python
# Use leave-one-out or 10-fold (many folds = many test points)
cv_indices = []
for i in range(len(X)):
    train_idx = np.arange(len(X)) != i
    test_idx = np.array([i])
    cv_indices.append((np.where(train_idx)[0], test_idx))

# Or use stratified k-fold
cv_indices = CrossValidationStrategy.stratified_kfold(y, n_splits=len(X) if len(X) < 10 else 10)
```

## See Also

- [Scaffold Splitting](scaffold_splitting.md) — Avoid data leakage
- [Model Evaluation](model_evaluation.md) — Understand metrics
- [Quick Start](../examples/quick_start.md) — Full example with CV
- [Workflow Example](../examples/workflow.md) — End-to-end pipeline

---

**Key Takeaway**: Always report cross-validation scores, not single train/test results! 📊
