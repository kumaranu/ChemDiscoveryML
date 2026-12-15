# QSAR Model Training

Train, predict, and interpret QSAR models.

## Overview

The training module provides:

- **Model factory**: Train regression or classification models
- **Multiple algorithms**: XGBoost (best), Random Forest, Linear models
- **Feature importance**: Understand what matters
- **Saving/loading**: Deploy models in production
- **Hyperparameter tuning**: Optimize performance

## Basic Model Training

### Train a Regression Model

```python
from qsar_models.train import ModelFactory
from qsar_models.descriptors import DescriptorCalculator
import numpy as np

# 1. Prepare data
X = ...  # (n_samples, n_features) fingerprints + descriptors
y = ...  # (n_samples,) activities

# 2. Train
model = ModelFactory.train_regression(
    X_train, y_train,
    X_test=X_test, y_test=y_test,
    model_type="xgboost"
)

# 3. Predict
predictions = model.predict(X_test)

# 4. Evaluate
from model_evaluation.metrics import RegressionEvaluator
metrics = RegressionEvaluator.evaluate(y_test, predictions)
print(f"R² = {metrics['R2']:.3f}")
```

### Available Model Types

| Model | Type | Pros | Cons |
|-------|------|------|------|
| XGBoost | Gradient boosting | Best accuracy, non-linear | Slow training, overfitting risk |
| Random Forest | Ensemble trees | Fast, robust | Less accurate than XGBoost |
| Linear | Ridge/Lasso | Interpretable, fast | Assumes linear relationships |

```python
# Try different models
for model_type in ["xgboost", "random_forest", "linear"]:
    model = ModelFactory.train_regression(
        X_train, y_train,
        model_type=model_type
    )
    pred = model.predict(X_test)
    r2 = RegressionEvaluator.evaluate(y_test, pred)['R2']
    print(f"{model_type}: R² = {r2:.3f}")
```

### Train Classification Model

```python
# Binary classification: active (1) vs inactive (0)
y_binary = np.array([0, 1, 1, 0, 1, 0, 1, 1])

model = ModelFactory.train_classification(
    X_train, y_binary,
    model_type="xgboost"
)

# Predict probabilities
y_pred_proba = model.predict_proba(X_test)  # Shape: (n_test, 2)
# Column 0: probability of inactive
# Column 1: probability of active

# Evaluate
from model_evaluation.metrics import ClassificationEvaluator
metrics = ClassificationEvaluator.evaluate(y_test, y_pred_proba[:, 1])
print(f"AUC-ROC = {metrics['AUC_ROC']:.3f}")
```

## Understanding Model Output

### Training Progress

```python
model = ModelFactory.train_regression(
    X_train, y_train,
    X_test=X_test, y_test=y_test,
    model_type="xgboost",
    verbose=True  # Show training progress
)

# Output:
# Training R²: 0.95
# Test R²: 0.72
# (Gap indicates overfitting)
```

**Interpretation**:
- **Training R² ≈ Test R²**: Model generalizes well ✅
- **Training R² >> Test R²**: Model is overfitting ❌
- **Training R² << Test R²**: Unusual; check for data issues

### Cross-Validation Results

```python
from cross_validation.strategies import CrossValidationStrategy

cv_results = CrossValidationStrategy.cross_validate_regression(
    model, X, y, cv_indices
)

print(f"Cross-validation R²: {cv_results['mean_R2']:.3f} ± {cv_results['std_R2']:.3f}")
print(f"Cross-validation RMSE: {cv_results['mean_RMSE']:.3f}")

# Individual fold results
for fold, (r2, rmse) in enumerate(zip(cv_results['R2'], cv_results['RMSE']), 1):
    print(f"  Fold {fold}: R² = {r2:.3f}, RMSE = {rmse:.3f}")
```

## Feature Importance

Understand what features matter for predictions:

```python
# Get feature importance
importance = model.feature_importance()

# Returns DataFrame with columns: feature, importance
print(importance.head(10))

# Output:
#           feature  importance
# 0  Fingerprint_42        0.25
# 1  Fingerprint_156       0.18
# 2  LogP                  0.12
# 3  MolWeight             0.08
# ...
```

**Interpretation**:
- **High importance (0.2+)**: Feature significantly affects predictions
- **Low importance (<0.01)**: Feature has minimal effect
- **Zero importance**: Feature not used by model

### Visualize Feature Importance

```python
import matplotlib.pyplot as plt

importance = model.feature_importance()
top_features = importance.head(15)

plt.figure(figsize=(10, 6))
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel("Importance")
plt.title("Top 15 Most Important Features")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
```

### Use Feature Importance to Reduce Features

```python
# Remove low-importance features
importance = model.feature_importance()
threshold = 0.01

important_features = importance[importance['importance'] > threshold]
feature_indices = [i for i, row in important_features.iterrows()]

# Keep only important features
X_train_reduced = X_train[:, feature_indices]
X_test_reduced = X_test[:, feature_indices]

# Retrain with fewer features (usually faster, similar accuracy)
model_reduced = ModelFactory.train_regression(
    X_train_reduced, y_train,
    model_type="xgboost"
)
```

## Hyperparameter Tuning

Fine-tune model for better performance:

```python
# Default parameters
model = ModelFactory.train_regression(X_train, y_train, model_type="xgboost")

# Custom hyperparameters (varies by model type)
model = ModelFactory.train_regression(
    X_train, y_train,
    model_type="xgboost",
    hyperparameters={
        'max_depth': 6,           # Tree depth (3-10)
        'learning_rate': 0.1,     # Step size (0.01-0.3)
        'n_estimators': 100,      # Number of boosting rounds (50-500)
        'subsample': 0.8,         # Fraction of samples per round (0.5-1.0)
        'colsample_bytree': 0.8,  # Fraction of features per round (0.5-1.0)
    }
)
```

**Hyperparameter Guide**:

| Parameter | Range | Effect |
|-----------|-------|--------|
| max_depth | 3-10 | Higher = more complex (overfitting risk) |
| learning_rate | 0.01-0.3 | Lower = slower but better (more stable) |
| n_estimators | 50-500 | More = longer training, often better |
| subsample | 0.5-1.0 | Lower = less overfitting (noisier) |

### Grid Search for Best Hyperparameters

```python
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor

# Define parameter grid
param_grid = {
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.2],
    'n_estimators': [100, 200, 300]
}

# Grid search (warning: slow!)
model_xgb = XGBRegressor()
grid_search = GridSearchCV(
    model_xgb, param_grid,
    cv=5,  # 5-fold CV
    n_jobs=-1,  # Parallel
    verbose=1
)
grid_search.fit(X_train, y_train)

print(f"Best parameters: {grid_search.best_params_}")
print(f"Best CV score: {grid_search.best_score_:.3f}")

# Use best model
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)
```

## Saving & Loading Models

### Save for Later Use

```python
# Save trained model
model.save("my_qsar_model.pkl")
```

### Load Saved Model

```python
from qsar_models.train import QSARModel

# Load model
model = QSARModel()
model.load("my_qsar_model.pkl")

# Use for prediction
X_new = ...  # New molecules
predictions = model.predict(X_new)
```

### Production Deployment

```python
import pickle

# Save with metadata
metadata = {
    'model_type': 'xgboost',
    'training_date': '2024-01-15',
    'training_set_size': len(X_train),
    'test_r2': 0.72,
    'features': list(feature_names),
    'cv_r2': 0.70,
    'cv_std': 0.03
}

with open('model_metadata.json', 'w') as f:
    import json
    json.dump(metadata, f, indent=2)

# Save model
model.save("model.pkl")

# Later: Load and use
model = QSARModel()
model.load("model.pkl")
predictions = model.predict(X_new)
```

## Practical Workflow

### Full QSAR Pipeline

```python
from rdkit import Chem
import numpy as np
from qsar_models.descriptors import DescriptorCalculator
from qsar_models.train import ModelFactory
from scaffold_splitting.split_strategy import ScaffoldSplitter
from cross_validation.strategies import CrossValidationStrategy
from model_evaluation.metrics import RegressionEvaluator

# 1. Load data
smiles_list = [...] 
activities = np.array([...])
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

# 2. Generate descriptors
descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(smiles_list)
X = np.hstack([descriptors.values, fingerprints])

# 3. Split scaffold-aware
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y=activities, test_size=0.2
)

# 4. Train
model = ModelFactory.train_regression(
    X_train, y_train,
    X_test=X_test, y_test=y_test,
    model_type="xgboost"
)

# 5. Cross-validate
scaffolds = np.array([ScaffoldSplitter.get_scaffold(m) for m in molecules])
cv_indices = CrossValidationStrategy.scaffold_kfold_indices(scaffolds, n_splits=5)
cv_results = CrossValidationStrategy.cross_validate_regression(
    model, X, y, cv_indices
)

# 6. Evaluate
predictions = model.predict(X_test)
metrics = RegressionEvaluator.evaluate(y_test, predictions)

# 7. Inspect
importance = model.feature_importance()

# 8. Save
model.save("final_model.pkl")

# Report results
print("=== FINAL RESULTS ===")
print(f"Test R²:     {metrics['R2']:.3f}")
print(f"Test RMSE:   {metrics['RMSE']:.3f}")
print(f"CV R²:       {cv_results['mean_R2']:.3f} ± {cv_results['std_R2']:.3f}")
print(f"Top features: {importance.head(5)['feature'].tolist()}")
```

## Common Issues

### Issue: Model Overfitting

```
Problem: Training R² = 0.95, Test R² = 0.60
Solutions:
  1. Use more training data
  2. Reduce model complexity (smaller trees, higher learning_rate)
  3. Increase regularization (higher subsample/colsample_bytree)
  4. Remove noisy features (use feature importance)
```

### Issue: Poor Performance on Test Set

```
Problem: Cross-validation R² = 0.70, but test R² = 0.50
Solutions:
  1. Check for data leakage (similar molecules in train/test)
  2. Use scaffold-aware splitting
  3. Try ensemble of multiple models
  4. Collect more diverse training data
```

### Issue: Model Too Slow

```
Problem: Training takes forever
Solutions:
  1. Use Linear model instead of XGBoost
  2. Reduce n_estimators (100 instead of 500)
  3. Remove low-importance features first
  4. Sample dataset if > 10,000 molecules
```

## See Also

- [Descriptors](descriptors.md) — Feature engineering
- [Cross-Validation](cross_validation.md) — Robust evaluation
- [Model Evaluation](model_evaluation.md) — Assess performance
- [Quick Start](../examples/quick_start.md) — Full example
- [Workflow Example](../examples/workflow.md) — End-to-end pipeline

---

**Key Takeaway**: Start simple (Linear), then try complex (XGBoost). Use cross-validation and feature importance to understand your model! 🤖
