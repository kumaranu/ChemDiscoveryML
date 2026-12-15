# Full Workflow Example

Build a complete QSAR model from scratch.

## Scenario

You have a dataset of 150 small-molecule compounds with experimental IC50 values (enzyme inhibition). Your goal: Build a predictive QSAR model to identify promising candidates for further testing.

## Step 1: Import and Prepare Data

```python
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw

# Load your data
# Format: CSV with columns SMILES, IC50
data = pd.read_csv('inhibitors.csv')
print(f"Dataset: {len(data)} compounds")
print(data.head())

# Output:
#                        SMILES         IC50
# 0  c1ccccc1CCNC(=O)c2ccccc2       0.45
# 1  CCc1ccc(C(=O)Nc2ccccc2)cc1  0.62
# ...

# Prepare molecules and activities
smiles_list = data['SMILES'].tolist()
ic50_values = data['IC50'].values

# Convert SMILES to RDKit molecules
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

# Validate (remove any invalid SMILES)
valid_indices = [i for i, m in enumerate(molecules) if m is not None]
molecules = [molecules[i] for i in valid_indices]
ic50_values = ic50_values[valid_indices]
smiles_list = [smiles_list[i] for i in valid_indices]

print(f"Valid molecules: {len(molecules)}")

# Convert IC50 (nM) to pIC50 (more linear, common in QSAR)
pIC50 = -np.log10(ic50_values / 1e9)  # Assuming IC50 in nM
activity = pIC50

print(f"Activity range: {activity.min():.2f} - {activity.max():.2f} pIC50")
```

## Step 2: Generate Molecular Features

```python
from qsar_models.descriptors import DescriptorCalculator

# Calculate descriptors and fingerprints
print("Generating descriptors and fingerprints...")
descriptors_df, fingerprints = DescriptorCalculator.calculate_from_smiles(
    smiles_list,
    fingerprint_type="morgan"  # Morgan 2048-bit (default)
)

print(f"Descriptors: {descriptors_df.shape}")  # (150, 13)
print(f"Fingerprints: {fingerprints.shape}")    # (150, 2048)

# Combine for model training
X = np.hstack([descriptors_df.values, fingerprints])
y = activity

print(f"Feature matrix: {X.shape}")  # (150, 2061)
print(f"Activity vector: {y.shape}")  # (150,)

# Optional: Inspect descriptor statistics
print("\nDescriptor statistics:")
print(descriptors_df.describe())
```

## Step 3: Analyze Chemical Space

```python
from chemical_space_analysis.space import DimensionalityReduction, ChemicalSpaceAnalyzer

# Assess diversity
print("=== Chemical Space Analysis ===")
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X)
print(f"Mean pairwise distance: {diversity['mean_distance']:.3f}")
print(f"Std pairwise distance:  {diversity['std_distance']:.3f}")

# Cluster analysis
clustering = ChemicalSpaceAnalyzer.clustering_analysis(X, n_clusters=5)
print(f"\nCluster distribution: {clustering['cluster_sizes']}")

# Detect outliers
outliers, outlier_scores = ChemicalSpaceAnalyzer.outlier_detection(X, contamination=0.05)
n_outliers = sum(outliers)
print(f"Outliers detected: {n_outliers} ({100*n_outliers/len(X):.1f}%)")

if n_outliers > 0:
    outlier_indices = np.where(outliers)[0]
    print(f"Outlier molecules: {[smiles_list[i] for i in outlier_indices[:5]]}")

# Visualize
X_pca, _ = DimensionalityReduction.pca(X, n_components=2)

import matplotlib.pyplot as plt
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
scatter1 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis', alpha=0.6)
plt.colorbar(scatter1, label='pIC50')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA: Activity Distribution')

plt.subplot(1, 2, 2)
colors = ['red' if o else 'blue' for o in outliers]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=colors, alpha=0.6)
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('PCA: Outliers (red) vs Normal (blue)')

plt.tight_layout()
plt.show()
```

## Step 4: Split Data (Scaffold-Aware)

```python
from scaffold_splitting.split_strategy import ScaffoldSplitter

# Split respecting molecular scaffolds
print("\n=== Splitting Data ===")
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules,
    y=y,
    test_size=0.2,
    random_state=42
)

print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Verify no scaffold overlap
train_molecules = [molecules[i] for i in range(len(X_train))]
test_molecules = [molecules[i] for i in range(len(X_train), len(molecules))]

train_scaffolds = set(ScaffoldSplitter.get_scaffold(m) for m in train_molecules)
test_scaffolds = set(ScaffoldSplitter.get_scaffold(m) for m in test_molecules)
overlap = train_scaffolds & test_scaffolds

print(f"Unique training scaffolds: {len(train_scaffolds)}")
print(f"Unique test scaffolds: {len(test_scaffolds)}")
print(f"Scaffold overlap: {len(overlap)} (should be 0)")
```

## Step 5: Train Model

```python
from qsar_models.train import ModelFactory

# Try different model types
print("\n=== Model Training ===")
results = {}

for model_type in ["linear", "random_forest", "xgboost"]:
    print(f"\nTraining {model_type}...")
    
    model = ModelFactory.train_regression(
        X_train, y_train,
        X_test=X_test, y_test=y_test,
        model_type=model_type,
        verbose=True
    )
    
    results[model_type] = model

# Select best model (usually XGBoost)
best_model = results["xgboost"]
print("\n=== Selected: XGBoost ===")
```

## Step 6: Cross-Validation Evaluation

```python
from cross_validation.strategies import CrossValidationStrategy
from model_evaluation.metrics import RegressionEvaluator

print("\n=== Cross-Validation ===")

# Get scaffold-aware CV indices
scaffolds_all = np.array([
    ScaffoldSplitter.get_scaffold(m) for m in molecules
])

cv_indices = CrossValidationStrategy.scaffold_kfold_indices(
    scaffolds_all, n_splits=5, random_state=42
)

# Cross-validate
cv_results = CrossValidationStrategy.cross_validate_regression(
    best_model, X, y, cv_indices
)

print(f"Cross-validation Results (5-fold):")
print(f"  Mean R²:  {cv_results['mean_R2']:.3f}")
print(f"  Std R²:   {cv_results['std_R2']:.3f}")
print(f"  Mean RMSE: {cv_results['mean_RMSE']:.3f}")
print(f"  Std RMSE:  {cv_results['std_RMSE']:.3f}")

# Check individual folds
print(f"\nPer-fold R²:")
for fold, r2 in enumerate(cv_results['R2'], 1):
    print(f"  Fold {fold}: {r2:.3f}")

# Flag if large variance
if cv_results['std_R2'] > 0.1:
    print("⚠ Warning: High variance across folds (consider more data)")
```

## Step 7: Analyze Results

```python
print("\n=== Test Set Performance ===")

# Make predictions on test set
y_pred = best_model.predict(X_test)

# Evaluate
test_metrics = RegressionEvaluator.evaluate(y_test, y_pred)

print(f"R² Score:          {test_metrics['R2']:.3f}")
print(f"RMSE:              {test_metrics['RMSE']:.3f} pIC50 units")
print(f"MAE:               {test_metrics['MAE']:.3f} pIC50 units")
print(f"Spearman r:        {test_metrics['Spearman_r']:.3f}")
print(f"Pearson r:         {test_metrics['Pearson_r']:.3f}")

# Visualize predictions
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.6, s=100, edgecolors='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Measured pIC50')
plt.ylabel('Predicted pIC50')
plt.title(f'Model Predictions (R² = {test_metrics["R2"]:.3f})')
plt.grid(True, alpha=0.3)

# Add some statistics
residuals = y_test - y_pred
plt.text(0.05, 0.95, f'RMSE: {test_metrics["RMSE"]:.3f}\nMAE: {test_metrics["MAE"]:.3f}',
         transform=plt.gca().transAxes, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
plt.show()
```

## Step 8: Feature Importance

```python
print("\n=== Feature Importance ===")

# Get top features
importance_df = best_model.feature_importance()
top_15 = importance_df.head(15)

print("Top 15 Most Important Features:")
print(top_15.to_string())

# Visualize
plt.figure(figsize=(10, 6))
plt.barh(range(len(top_15)), top_15['importance'])
plt.yticks(range(len(top_15)), top_15['feature'], fontsize=9)
plt.xlabel('Importance')
plt.title('Top 15 Features for IC50 Prediction')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Identify descriptor vs fingerprint contributions
desc_importance = top_15[top_15['feature'].str.startswith(('MW', 'LogP', 'HBA', 'HBD', 'Rot'))]
print(f"\nDescriptor features in top 15: {len(desc_importance)}")
print(f"Fingerprint features in top 15: {15 - len(desc_importance)}")
```

## Step 9: Predictions on New Compounds

```python
# Score new candidate molecules
new_smiles = [
    "c1ccccc1CCNC(=O)c2ccc(F)cc2",
    "CCc1ccc(C(=O)Nc2ccccc2F)cc1",
    "c1ccc(cc1)C(=O)Nc2ccc(C)cc2"
]

# Generate features
new_descriptors, new_fps = DescriptorCalculator.calculate_from_smiles(new_smiles)
X_new = np.hstack([new_descriptors.values, new_fps])

# Predict
new_predictions = best_model.predict(X_new)

# Display results
print("\n=== Predictions for New Compounds ===")
for smi, pred in zip(new_smiles, new_predictions):
    print(f"{smi[:50]:50s} → pIC50 = {pred:.2f}")
```

## Step 10: Save Model

```python
# Save trained model
best_model.save("ic50_qsar_model.pkl")

# Save metadata
import json
metadata = {
    'model_type': 'xgboost',
    'training_date': '2024-01-15',
    'training_set_size': len(X_train),
    'test_set_size': len(X_test),
    'test_r2': float(test_metrics['R2']),
    'test_rmse': float(test_metrics['RMSE']),
    'cv_r2': float(cv_results['mean_R2']),
    'cv_std': float(cv_results['std_R2']),
    'n_features': X.shape[1],
    'fingerprint_type': 'morgan',
    'descriptor_count': 13
}

with open("model_metadata.json", 'w') as f:
    json.dump(metadata, f, indent=2)

print("Model saved to ic50_qsar_model.pkl")
print("Metadata saved to model_metadata.json")
```

## Summary Report

```python
print("""
╔════════════════════════════════════════════╗
║          QSAR Model Report                 ║
╚════════════════════════════════════════════╝

Dataset:
  - Total compounds: 150
  - Training set: 120
  - Test set: 30
  - Activity range: {:.2f} - {:.2f} pIC50

Model Performance:
  - Algorithm: XGBoost
  - Test R²: {:.3f}
  - Test RMSE: {:.3f}
  - Cross-validation R²: {:.3f} ± {:.3f}

Quality Indicators:
  - CV variance: {'LOW ✓' if cv_results['std_R2'] < 0.05 else 'HIGH ⚠'}
  - Overfitting risk: {'Low ✓' if test_metrics['R2'] > cv_results['mean_R2'] - 0.1 else 'High ⚠'}
  - Training data quality: {'Good ✓' if len(outliers) < 0.1 * len(X) else 'Poor ⚠'}

Top 5 Features:
  1. {importance_df.iloc[0]['feature']}: {importance_df.iloc[0]['importance']:.3f}
  2. {importance_df.iloc[1]['feature']}: {importance_df.iloc[1]['importance']:.3f}
  3. {importance_df.iloc[2]['feature']}: {importance_df.iloc[2]['importance']:.3f}
  4. {importance_df.iloc[3]['feature']}: {importance_df.iloc[3]['importance']:.3f}
  5. {importance_df.iloc[4]['feature']}: {importance_df.iloc[4]['importance']:.3f}

Recommendation:
  Model is ready for predictions on new compounds.
╚════════════════════════════════════════════╝
""".format(
    activity.min(), activity.max(),
    test_metrics['R2'], test_metrics['RMSE'],
    cv_results['mean_R2'], cv_results['std_R2']
))
```

## Key Insights from This Workflow

1. **Scaffold-aware splitting** ensures your test set is truly independent
2. **Cross-validation** provides realistic performance estimates
3. **Feature importance** reveals which molecular properties matter
4. **Multiple metrics** (R², RMSE, Spearman) tell the complete story
5. **Chemical space analysis** helps understand data quality

## Next Steps

- Integrate predictions into your screening pipeline
- Use predictions to guide lead optimization
- Retrain periodically as new data becomes available
- Consider ensemble models for better performance

---

[← Back to Examples](index.md)
