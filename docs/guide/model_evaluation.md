# Model Evaluation

Comprehensive metrics for regression, classification, and calibration.

## Overview

Proper model evaluation requires more than just accuracy. ChemDiscoveryML provides a full suite of metrics:

- **Regression**: R², RMSE, MAE (continuous properties)
- **Classification**: AUC-ROC, Sensitivity, Specificity, MCC (binary/multi-class)
- **Calibration**: ECE, MCE (reliability of predicted probabilities)

## Regression Metrics

Use when predicting continuous properties: IC50, pKa, LogP, etc.

### R² (Coefficient of Determination)

**What it means**: Fraction of variance explained by the model (0-1 scale).

```python
from model_evaluation.metrics import RegressionEvaluator

y_true = np.array([1.5, 2.3, 3.1, 2.8, 2.9])
y_pred = np.array([1.4, 2.5, 3.0, 2.9, 2.7])

metrics = RegressionEvaluator.evaluate(y_true, y_pred)
print(f"R² = {metrics['R2']:.3f}")
```

**Interpretation**:
- **R² = 1.0**: Perfect predictions
- **R² = 0.9**: Excellent (90% variance explained)
- **R² = 0.7**: Good (useful predictions)
- **R² = 0.5**: Moderate (poor predictions)
- **R² = 0.0**: Model performs like mean baseline
- **R² < 0.0**: Model worse than predicting mean

**Use for**: Overall model performance assessment

### RMSE (Root Mean Squared Error)

**What it means**: Average prediction error (in original units).

```python
print(f"RMSE = {metrics['RMSE']:.3f} pKa units")
```

**Interpretation**:
- **RMSE = 0.5**: Predictions within ±0.5 pKa units on average
- **RMSE = 2.0**: Predictions within ±2.0 pKa units
- Lower is better
- Sensitive to outliers (large errors penalized more)

**Use for**: Communicating error magnitude to end users

### MAE (Mean Absolute Error)

**What it means**: Average absolute prediction error.

```python
print(f"MAE = {metrics['MAE']:.3f} pKa units")
```

**Interpretation**:
- **MAE = 0.3**: Half of predictions within ±0.3 pKa units
- Lower is better
- Less sensitive to outliers than RMSE

**Use for**: When outliers shouldn't dominate error calculation

### MAPE (Mean Absolute Percentage Error)

**What it means**: Percentage error relative to true values.

```python
print(f"MAPE = {metrics['MAPE']:.1f}%")
```

**Use for**: Comparing models on different scales

### Spearman Correlation

**What it means**: Rank correlation (how well rankings match).

```python
print(f"Spearman r = {metrics['Spearman_r']:.3f}")
```

**Use for**: Virtual screening (ranking matters more than absolute values)

## Example: Regression Evaluation

```python
from model_evaluation.metrics import RegressionEvaluator
from qsar_models.train import ModelFactory

# Train and predict
model = ModelFactory.train_regression(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate
metrics = RegressionEvaluator.evaluate(y_test, y_pred)

print("=== Regression Results ===")
print(f"R² Score:          {metrics['R2']:.3f}")
print(f"RMSE:              {metrics['RMSE']:.3f} units")
print(f"MAE:               {metrics['MAE']:.3f} units")
print(f"Spearman r:        {metrics['Spearman_r']:.3f}")
print(f"Pearson r:         {metrics['Pearson_r']:.3f}")
```

## Classification Metrics

Use when predicting categories: active/inactive, low/medium/high, etc.

### AUC-ROC (Area Under Receiver Operating Characteristic)

**What it means**: Probability that model ranks a random active higher than a random inactive.

```python
from model_evaluation.metrics import ClassificationEvaluator

y_true = np.array([0, 1, 1, 0, 1, 0])  # Binary: 0=inactive, 1=active
y_pred_proba = np.array([0.2, 0.9, 0.8, 0.3, 0.7, 0.4])

metrics = ClassificationEvaluator.evaluate(y_true, y_pred_proba)
print(f"AUC-ROC = {metrics['AUC_ROC']:.3f}")
```

**Interpretation**:
- **AUC = 1.0**: Perfect (always ranks actives higher)
- **AUC = 0.9**: Excellent
- **AUC = 0.7**: Good
- **AUC = 0.5**: Random (no discriminative power)

**Use for**: Classification performance, comparison across thresholds

### Sensitivity & Specificity

**Sensitivity** (True Positive Rate): Fraction of actives correctly identified

```python
print(f"Sensitivity (TPR) = {metrics['Sensitivity']:.3f}")
```

**Specificity** (True Negative Rate): Fraction of inactives correctly identified

```python
print(f"Specificity (TNR) = {metrics['Specificity']:.3f}")
```

**Trade-off**: Increasing sensitivity decreases specificity (and vice versa).

### BEDROC (Boltzmann Enhanced Discrimination ROC)

**What it means**: AUC-ROC for early recognition (rewards ranking actives at top).

```python
print(f"BEDROC = {metrics['BEDROC']:.3f}")
```

**Interpretation**:
- **BEDROC = 1.0**: Perfect early recognition
- **BEDROC = 0.5**: Random
- **BEDROC < 0.5**: Worse than random (inverted ranking)

**Use for**: Virtual screening (finding top candidates matters)

### MCC (Matthews Correlation Coefficient)

**What it means**: Balanced measure for imbalanced datasets.

```python
print(f"MCC = {metrics['MCC']:.3f}")
```

**Use for**: When classes are imbalanced; value -1 to +1

## Classification Example

```python
from model_evaluation.metrics import ClassificationEvaluator

# Active/inactive prediction
y_true_binary = np.array([0, 1, 1, 0, 1, 0, 1, 1, 0])
y_pred_proba = np.array([0.2, 0.85, 0.9, 0.3, 0.75, 0.4, 0.8, 0.88, 0.1])

metrics = ClassificationEvaluator.evaluate(y_true_binary, y_pred_proba)

print("=== Classification Results ===")
print(f"AUC-ROC:           {metrics['AUC_ROC']:.3f}")
print(f"Sensitivity (TPR): {metrics['Sensitivity']:.3f}")
print(f"Specificity (TNR): {metrics['Specificity']:.3f}")
print(f"BEDROC:            {metrics['BEDROC']:.3f}")
print(f"MCC:               {metrics['MCC']:.3f}")
```

## Calibration Analysis

Assess whether predicted probabilities match actual outcomes.

### Expected Calibration Error (ECE)

**What it means**: Average difference between predicted and actual probability.

```python
from model_evaluation.metrics import CalibrationAnalyzer

y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
y_pred_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3, 0.6, 0.85])

calibration = CalibrationAnalyzer.analyze(y_true, y_pred_proba, n_bins=5)
print(f"ECE = {calibration['ECE']:.3f}")
```

**Interpretation**:
- **ECE = 0.05**: Well-calibrated (predictions match outcomes)
- **ECE = 0.20**: Poorly calibrated (adjust thresholds)
- Lower is better

### Recalibration

If your model is poorly calibrated, recalibrate:

```python
from sklearn.calibration import CalibratedClassifierCV

# Recalibrate using held-out validation set
calibrator = CalibratedClassifierCV(model, method='isotonic', cv=5)
calibrator.fit(X_val, y_val)

# Now predictions are better calibrated
y_pred_calibrated = calibrator.predict_proba(X_test)[:, 1]
```

## Metric Selection Guide

### For Regression

| Task | Primary Metric | Secondary |
|------|---|---|
| General QSAR | R² | RMSE |
| Virtual screening (ranking) | Spearman r | R² |
| Small dataset | MAE | Spearman r |
| Publication | R² + RMSE | Pearson r |

### For Classification

| Task | Primary Metric | Why |
|------|---|---|
| Balanced dataset | AUC-ROC | Threshold-independent |
| Imbalanced dataset | BEDROC or MCC | Accounts for class imbalance |
| Virtual screening | BEDROC | Rewards early recognition |
| Medical/regulatory | Sensitivity + Specificity | Context-dependent trade-off |

## Common Pitfalls

### Pitfall 1: Reporting Only R²

```python
# BAD: Only report R²
print(f"Model performance: R² = 0.85")

# GOOD: Report multiple metrics
print(f"R² = {metrics['R2']:.3f}, RMSE = {metrics['RMSE']:.3f}")
```

### Pitfall 2: Using Test-Set Metrics for Comparison

```python
# BAD: Different test sets → unfair comparison
model_A_R2 = 0.85 (test set 1)
model_B_R2 = 0.80 (test set 2)
# Can't compare!

# GOOD: Use cross-validation
cv_A = cross_validate(model_A, X, y)
cv_B = cross_validate(model_B, X, y)
# Now comparable
```

### Pitfall 3: Ignoring Calibration in Classification

```python
# BAD: High AUC but poorly calibrated
print(f"AUC-ROC = 0.92")  # Looks great!
# But predictions of 0.9 probability occur 60% of the time

# GOOD: Check both
print(f"AUC-ROC = 0.92, ECE = 0.15")  # Needs recalibration
```

## Metric Comparison with CV

### How They Fit Together

```python
from cross_validation.strategies import CrossValidationStrategy
from model_evaluation.metrics import RegressionEvaluator

# Cross-validation: estimates generalization
cv_results = CrossValidationStrategy.cross_validate_regression(
    model, X, y, cv_indices
)
print(f"Cross-validation R² = {cv_results['mean_R2']:.3f}")

# Test-set evaluation: final performance on held-out data
y_pred_test = model.predict(X_test)
test_metrics = RegressionEvaluator.evaluate(y_test, y_pred_test)
print(f"Test set R² = {test_metrics['R2']:.3f}")

# Note: CV R² should be close to test-set R²
# If vastly different, indicates overfitting or data leakage
```

## See Also

- [Cross-Validation](cross_validation.md) — Robust evaluation strategy
- [Quick Start](../examples/quick_start.md) — Full example with evaluation
- [Workflow Example](../examples/workflow.md) — End-to-end pipeline
- [FAQ](../faq.md) — Common questions about metrics

---

**Key Takeaway**: Use cross-validation R² for internal evaluation, but always report test-set metrics for final claims! 📈
