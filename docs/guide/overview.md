# User Guide Overview

ChemDiscoveryML is organized into 6 core modules, each handling a specific aspect of QSAR model development.

## Module Architecture

```
Your Data (SMILES/Molecules)
        ↓
   Descriptors (qsar_models)
        ↓
   Scaffold Splitting (scaffold_splitting)
        ↓
   Train/Test Sets
        ↓
   Model Training (qsar_models)
        ↓
   Predictions
        ↓
   Evaluation (model_evaluation)
        ↓
   Chemical Space Analysis (chemical_space_analysis)
```

## The 6 Core Modules

### 1. [QSAR Models](descriptors.md) — `qsar_models`
Molecular descriptor generation and model training.

**Key Classes:**
- `DescriptorCalculator` — Generate descriptors and fingerprints
- `QSARModel` — Train and use QSAR models
- `ModelFactory` — Convenience functions for model training

**Use when:** You need to calculate molecular properties or train ML models

### 2. [Scaffold Splitting](scaffold_splitting.md) — `scaffold_splitting`
Prevent data leakage with scaffold-aware splitting.

**Key Classes:**
- `ScaffoldSplitter` — Split by Murcko scaffolds
- `TimeSeriesSplitter` — Chronological splitting
- `GroupSplitter` — Group-aware splitting

**Use when:** You need to properly split molecular datasets

### 3. [Cross-Validation](cross_validation.md) — `cross_validation`
Advanced cross-validation and scoring strategies.

**Key Classes:**
- `CrossValidationStrategy` — Scaffold-aware k-fold
- `ModelScorer` — Score models with multiple metrics

**Use when:** You need robust performance estimation

### 4. [Model Evaluation](model_evaluation.md) — `model_evaluation`
Comprehensive evaluation metrics for regression and classification.

**Key Classes:**
- `RegressionEvaluator` — Regression metrics
- `ClassificationEvaluator` — Classification metrics
- `CalibrationAnalyzer` — Calibration analysis

**Use when:** You need to evaluate model performance

### 5. [Chemical Space Analysis](chemical_space.md) — `chemical_space_analysis`
Visualize and understand molecular space.

**Key Classes:**
- `DimensionalityReduction` — PCA, t-SNE, UMAP
- `ChemicalSpaceAnalyzer` — Diversity and coverage
- `FeatureSpace` — Feature analysis

**Use when:** You need to visualize or analyze your dataset

### 6. [QSAR Training](qsar_training.md) — `qsar_models`
Train and use QSAR models for prediction.

**Key Classes:**
- `QSARModel` — Wrapper for ML models
- `ModelFactory` — Training convenience functions

**Use when:** You're ready to train your model

## Typical Workflow

```python
# 1. Load data
molecules = [Chem.MolFromSmiles(smi) for smi in smiles_list]

# 2. Generate descriptors
descriptors, fps = DescriptorCalculator.calculate_from_smiles(smiles_list)

# 3. Split data (scaffold-aware!)
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y=y, test_size=0.2
)

# 4. Train model
model = ModelFactory.train_regression(X_train, y_train)

# 5. Evaluate
predictions = model.predict(X_test)
metrics = RegressionEvaluator.evaluate(y_test, predictions)

# 6. Analyze space
X_pca, pca = DimensionalityReduction.pca(X_train)
diversity = ChemicalSpaceAnalyzer.diversity_analysis(X_train)
```

## Next Steps

Choose a topic to dive deeper:

- **[Descriptors](descriptors.md)** — Learn how to generate molecular features
- **[Scaffold Splitting](scaffold_splitting.md)** — Understand data leakage prevention
- **[Cross-Validation](cross_validation.md)** — Master CV strategies
- **[Model Evaluation](model_evaluation.md)** — Evaluate your models
- **[Chemical Space Analysis](chemical_space.md)** — Visualize your data
- **[QSAR Training](qsar_training.md)** — Train your models

Or jump to [Examples](../examples/quick_start.md) for working code!
