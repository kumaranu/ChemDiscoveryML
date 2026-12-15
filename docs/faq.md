# Frequently Asked Questions

## Installation & Setup

### Q: How do I install ChemDiscoveryML?

A: Clone the repository and install dependencies:

```bash
git clone https://github.com/kumaranu/ChemDiscoveryML.git
cd ChemDiscoveryML
pip install -r requirements.txt
```

### Q: What are the system requirements?

A: Python 3.8+, numpy, scipy, pandas, rdkit, scikit-learn, xgboost. See `requirements.txt` for full list.

### Q: Can I use it on Windows/Mac/Linux?

A: Yes! ChemDiscoveryML works on all platforms. RDKit can sometimes be tricky to install on Windows — conda is recommended:

```bash
conda install -c conda-forge rdkit
```

## Using the Library

### Q: What's the difference between descriptors and fingerprints?

A: 
- **Descriptors** are continuous numerical properties (e.g., molecular weight, LogP)
- **Fingerprints** are binary vectors representing structural patterns (e.g., Morgan fingerprints)

Use descriptors for interpretability, fingerprints for ML models.

### Q: Why should I use scaffold-aware splitting?

A: **Data leakage prevention!** If you split randomly, structurally similar compounds might appear in both train and test sets, leading to overly optimistic performance estimates. Scaffold-aware splitting keeps similar compounds together.

### Q: How do I choose between XGBoost, Random Forest, and Linear models?

A: 
- **XGBoost**: Best predictive performance, but less interpretable
- **Random Forest**: Good balance of performance and interpretability
- **Linear**: Most interpretable, good for understanding relationships

Start with XGBoost for best performance.

### Q: What fingerprint should I use?

A: 
- **Morgan (default)**: Most commonly used, good for drug discovery
- **MACCS**: Structural keys, good for similarity searching
- **Topological**: Less common, useful for path-based analysis

Morgan fingerprints are recommended for most applications.

## Model Development

### Q: How many molecules do I need for a QSAR model?

A: Minimum: 20-30 molecules. Ideal: 50-100+. QSAR models perform better with more diverse data.

### Q: What's a good R² value?

A: Depends on context:
- R² > 0.7: Good model, useful for predictions
- R² > 0.8: Excellent model, reliable predictions
- R² < 0.5: Model is weak, needs improvement

Always use cross-validation (not just test set R²).

### Q: How do I improve my model?

A: 
1. Add more training data
2. Try different fingerprint types
3. Use hyperparameter optimization (grid search, Bayesian)
4. Engineer new features
5. Remove outliers
6. Try different model types

### Q: What's the difference between R² and Q²?

A: 
- **R²** = performance on training/test set (can overfit)
- **Q²** = performance during cross-validation (more realistic)

Always report Q² or cross-validation metrics for fair comparison.

### Q: How do I handle imbalanced classification datasets?

A: Use `StratifiedKFold` to maintain class balance across folds:

```python
cv_indices = CrossValidationStrategy.stratified_kfold(X, y, n_splits=5)
```

## Evaluation & Validation

### Q: What's BEDROC and when should I use it?

A: BEDROC (Boltzmann Enhanced Discrimination ROC) measures early recognition performance. Use for virtual screening when you care about finding actives early in a ranked list.

### Q: How do I know if my model is overfit?

A: Compare metrics across train, validation, and test sets:
- Large gap = overfitting
- Small gap = good generalization

Use cross-validation for robust estimates.

### Q: What does calibration mean?

A: A calibrated model's predicted probabilities match actual outcomes. Use `CalibrationAnalyzer` to check:

```python
ece = CalibrationAnalyzer.expected_calibration_error(y_true, y_pred_proba)
```

Lower ECE = better calibration.

## Chemical Space

### Q: How do I visualize my molecular dataset?

A: Use dimensionality reduction:

```python
X_pca, _ = DimensionalityReduction.pca(X)
X_tsne, _ = DimensionalityReduction.tsne(X)
X_umap, _ = DimensionalityReduction.umap(X)
# Then plot with matplotlib/plotly
```

### Q: How do I detect outliers?

A: Use Isolation Forest:

```python
outliers, scores = ChemicalSpaceAnalyzer.outlier_detection(X)
```

### Q: What does "coverage analysis" mean?

A: Checks if your test set comes from the same chemical space as training:

```python
coverage = ChemicalSpaceAnalyzer.coverage_analysis(X_train, X_test)
```

Low coverage = test molecules are extrapolations (risky predictions).

## Integration

### Q: How do I integrate ChemDiscoveryML with MolecularDockingKit?

A: Pipeline:
1. MolecularDockingKit: Virtual screen → Top candidates
2. ChemDiscoveryML: Property prediction → Prioritization
3. Use docking scores + QSAR predictions for final ranking

### Q: Can I use ChemDiscoveryML in a production API?

A: Yes! Save your model and serve predictions:

```python
model.save("model.pkl")
# Later...
model = QSARModel()
model.load("model.pkl")
predictions = model.predict(X_new)
```

## Troubleshooting

### Q: RDKit fails to install

A: Use conda (more reliable for RDKit):

```bash
conda install -c conda-forge rdkit
```

Or install in a fresh environment.

### Q: "Invalid SMILES" warnings

A: Validate SMILES before processing:

```python
valid_mols = [m for m in molecules if m is not None]
```

### Q: Tests fail with import errors

A: Ensure all dependencies are installed:

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Q: Memory issues with large datasets

A: Use fingerprints (more efficient than descriptors + fingerprints):

```python
fps = DescriptorCalculator.calculate_fingerprints(molecules)
# Use fps directly, not combined X
```

## Contributing

### Q: How do I contribute?

A: See [CONTRIBUTING.md](contributing.md). We welcome pull requests for:
- Bug fixes
- New features
- Documentation improvements
- Test additions

### Q: How do I report bugs?

A: Open an issue on [GitHub](https://github.com/kumaranu/ChemDiscoveryML/issues) with:
- Description of the problem
- Minimal reproducible example
- Python/library versions

## Citation

### Q: How do I cite ChemDiscoveryML?

A: 

```bibtex
@software{chemdiscoveryml,
  title={ChemDiscoveryML: A QSAR Platform for Drug Discovery},
  author={Kumar, Anu},
  year={2024},
  url={https://github.com/kumaranu/ChemDiscoveryML}
}
```

---

**Can't find your question?** Open an issue on [GitHub](https://github.com/kumaranu/ChemDiscoveryML/issues)!
