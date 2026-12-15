# model_evaluation API

API documentation for model evaluation metrics.

## Overview

The `model_evaluation` module provides:

- **RegressionEvaluator**: Metrics for continuous property prediction
- **ClassificationEvaluator**: Metrics for binary/multi-class problems
- **CalibrationAnalyzer**: Check if predicted probabilities are reliable

## RegressionEvaluator

```python
from model_evaluation.metrics import RegressionEvaluator
```

### Methods

#### `evaluate(y_true, y_pred)`

Compute all regression metrics.

**Parameters:**
- `y_true` (np.ndarray): True target values
- `y_pred` (np.ndarray): Predicted values

**Returns:**
- `metrics` (dict): Dictionary with keys:
  - `R2`: Coefficient of determination (0-1)
  - `RMSE`: Root mean squared error
  - `MAE`: Mean absolute error
  - `MAPE`: Mean absolute percentage error
  - `Spearman_r`: Spearman rank correlation
  - `Pearson_r`: Pearson correlation

**Example:**
```python
from model_evaluation.metrics import RegressionEvaluator
import numpy as np

y_true = np.array([1.5, 2.3, 3.1, 2.8, 2.9])
y_pred = np.array([1.4, 2.5, 3.0, 2.9, 2.7])

metrics = RegressionEvaluator.evaluate(y_true, y_pred)
print(f"R² = {metrics['R2']:.3f}")
print(f"RMSE = {metrics['RMSE']:.3f}")
```

### Metric Interpretations

| Metric | Range | Good Value | Poor Value |
|--------|-------|-----------|-----------|
| R² | 0-1 | > 0.7 | < 0.5 |
| RMSE | 0-∞ | Low | High |
| MAE | 0-∞ | Low | High |
| Spearman r | -1 to 1 | > 0.7 | < 0.5 |

## ClassificationEvaluator

```python
from model_evaluation.metrics import ClassificationEvaluator
```

### Methods

#### `evaluate(y_true, y_pred_proba)`

Compute all classification metrics.

**Parameters:**
- `y_true` (np.ndarray): True class labels (0, 1, ...)
- `y_pred_proba` (np.ndarray): Predicted probabilities for positive class

**Returns:**
- `metrics` (dict): Dictionary with keys:
  - `AUC_ROC`: Area under ROC curve (0-1)
  - `Sensitivity`: True positive rate (0-1)
  - `Specificity`: True negative rate (0-1)
  - `Precision`: True positives / (TP + FP)
  - `Recall`: Same as sensitivity
  - `F1_Score`: Harmonic mean of precision and recall
  - `BEDROC`: Early recognition metric
  - `MCC`: Matthews correlation coefficient (-1 to 1)

**Example:**
```python
from model_evaluation.metrics import ClassificationEvaluator

y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
y_pred_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.6, 0.85])

metrics = ClassificationEvaluator.evaluate(y_true, y_pred_proba)
print(f"AUC-ROC = {metrics['AUC_ROC']:.3f}")
print(f"BEDROC = {metrics['BEDROC']:.3f}")
```

### Metric Interpretations

| Metric | Range | Good Value | Use Case |
|--------|-------|-----------|----------|
| AUC-ROC | 0-1 | > 0.8 | General classification |
| Sensitivity | 0-1 | High | Minimize false negatives |
| Specificity | 0-1 | High | Minimize false positives |
| BEDROC | 0.5-1 | > 0.75 | Virtual screening |
| MCC | -1 to 1 | > 0.6 | Imbalanced data |

## CalibrationAnalyzer

```python
from model_evaluation.metrics import CalibrationAnalyzer
```

Assess whether predicted probabilities match actual outcomes.

### Methods

#### `analyze(y_true, y_pred_proba, n_bins=5)`

Analyze model calibration.

**Parameters:**
- `y_true` (np.ndarray): True class labels
- `y_pred_proba` (np.ndarray): Predicted probabilities
- `n_bins` (int): Number of probability bins for analysis

**Returns:**
- `calibration` (dict): Contains:
  - `ECE`: Expected calibration error
  - `MCE`: Maximum calibration error
  - `bin_counts`: Number of samples per bin
  - `bin_means`: Mean predicted probability per bin
  - `bin_accuracies`: Actual accuracy per bin

**Example:**
```python
from model_evaluation.metrics import CalibrationAnalyzer

calibration = CalibrationAnalyzer.analyze(
    y_true, y_pred_proba, n_bins=10
)

print(f"ECE = {calibration['ECE']:.3f}")
# ECE = 0.05 means predictions are ~5% off on average

if calibration['ECE'] > 0.1:
    print("⚠ Model is poorly calibrated; consider recalibration")
```

#### `expected_calibration_error(y_true, y_pred_proba, n_bins=5)`

Compute only ECE.

**Parameters:**
- `y_true`: True labels
- `y_pred_proba`: Predicted probabilities
- `n_bins`: Number of bins

**Returns:**
- `ece` (float): Expected calibration error

## Common Use Cases

### Regression Model Evaluation

```python
from model_evaluation.metrics import RegressionEvaluator
from qsar_models.train import ModelFactory

# Train and predict
model = ModelFactory.train_regression(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate
metrics = RegressionEvaluator.evaluate(y_test, y_pred)

print("=== Regression Results ===")
print(f"R² Score:    {metrics['R2']:.3f}")
print(f"RMSE:        {metrics['RMSE']:.3f} units")
print(f"MAE:         {metrics['MAE']:.3f} units")
print(f"Spearman r:  {metrics['Spearman_r']:.3f}")
```

### Classification Model Evaluation

```python
from model_evaluation.metrics import ClassificationEvaluator
from qsar_models.train import ModelFactory

# Binary classification
model = ModelFactory.train_classification(X_train, y_binary)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Evaluate
metrics = ClassificationEvaluator.evaluate(y_test, y_pred_proba)

print("=== Classification Results ===")
print(f"AUC-ROC:    {metrics['AUC_ROC']:.3f}")
print(f"Sensitivity: {metrics['Sensitivity']:.3f}")
print(f"Specificity: {metrics['Specificity']:.3f}")
print(f"BEDROC:      {metrics['BEDROC']:.3f}")
```

### Check Calibration

```python
from model_evaluation.metrics import CalibrationAnalyzer

calibration = CalibrationAnalyzer.analyze(y_test, y_pred_proba, n_bins=10)

print(f"ECE: {calibration['ECE']:.3f}")

if calibration['ECE'] > 0.15:
    print("⚠ Recalibrate model using CalibratedClassifierCV")
    
    from sklearn.calibration import CalibratedClassifierCV
    calibrator = CalibratedClassifierCV(model, method='isotonic', cv=5)
    calibrator.fit(X_val, y_val)
    
    # Use calibrator for predictions
    y_pred_calibrated = calibrator.predict_proba(X_test)[:, 1]
```

## Metric Selection Guide

### For Regression

**Always Report:**
- R² (overall fit)
- RMSE (error magnitude)

**Also Consider:**
- MAE (robust to outliers)
- Spearman r (for ranking)

### For Classification

**Binary Classification:**
- AUC-ROC (threshold-independent)
- Sensitivity/Specificity (depends on use case)
- BEDROC (for virtual screening)

**Imbalanced Data:**
- BEDROC or MCC (not accuracy)
- Sensitivity and specificity separately

## Comparison Across Models

```python
from model_evaluation.metrics import RegressionEvaluator

results = {}
for model_type in ["linear", "random_forest", "xgboost"]:
    model = ModelFactory.train_regression(
        X_train, y_train,
        model_type=model_type
    )
    pred = model.predict(X_test)
    metrics = RegressionEvaluator.evaluate(y_test, pred)
    results[model_type] = metrics

# Compare
for model_type, metrics in results.items():
    print(f"{model_type:15s} R² = {metrics['R2']:.3f}, RMSE = {metrics['RMSE']:.3f}")
```

## See Also

- [Model Evaluation Guide](../guide/model_evaluation.md)
- [Cross-Validation API](cross_validation.md)
- [QSAR Training API](qsar_models.md)
- [Quick Start](../examples/quick_start.md)

---

**Key Concept**: Use multiple metrics to understand model performance! 📊
