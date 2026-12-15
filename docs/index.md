# ChemDiscoveryML

**A QSAR platform for predicting molecular properties and prioritizing compounds for drug discovery.**

ChemDiscoveryML provides a comprehensive machine-learning pipeline for building Quantitative Structure-Activity Relationship (QSAR) models. It complements [MolecularDockingKit](https://github.com/kumaranu/MolecularDockingKit) for virtual screening workflows.

## Key Features

🧬 **Molecular Descriptors**
- Lipinski drug-likeness criteria
- Multiple fingerprint types (Morgan, MACCS, topological)
- Batch processing from SMILES strings

🔀 **Scaffold-Aware Splitting**
- Murcko scaffold extraction
- Prevents data leakage during train/test split
- Proper handling of structurally similar compounds

📊 **Advanced Evaluation Metrics**
- Regression: MAE, RMSE, RMSLE, R², Q²
- Classification: AUC-ROC, Enrichment Factor, BEDROC
- Calibration: ECE, MCE

🤖 **Multiple Model Types**
- XGBoost for gradient boosting
- Random Forest for ensemble methods
- Linear models for interpretability

📈 **Chemical Space Analysis**
- PCA, t-SNE, UMAP dimensionality reduction
- Diversity and coverage analysis
- Outlier detection

## Quick Start

```python
from qsar_models.descriptors import DescriptorCalculator
from qsar_models.train import ModelFactory
from scaffold_splitting.split_strategy import ScaffoldSplitter

# 1. Generate descriptors
descriptors, fps = DescriptorCalculator.calculate_from_smiles(
    ["CCO", "c1ccccc1"]
)

# 2. Split data (scaffold-aware)
(X_train, y_train), (X_test, y_test) = ScaffoldSplitter.split_by_scaffold(
    molecules, y, test_size=0.2
)

# 3. Train model
model = ModelFactory.train_regression(X_train, y_train)

# 4. Evaluate
predictions = model.predict(X_test)
```

## Why ChemDiscoveryML?

### Scientific Rigor
- Scaffold-aware splitting prevents data leakage
- Multiple evaluation metrics for comprehensive assessment
- Proper cross-validation strategies

### Production Ready
- 46 comprehensive tests (100% passing)
- Complete error handling
- Well-documented APIs

### Modular Design
- Each module is independent
- Easy to extend with new models/metrics
- Plug-and-play architecture

### Drug Discovery Focus
- Lipinski drug-likeness built-in
- Drug discovery specific metrics (BEDROC, Enrichment)
- Integration with cheminformatics tools

## Repository Structure

```
ChemDiscoveryML/
├── qsar_models/              QSAR training (descriptors, models)
├── scaffold_splitting/       Dataset splitting (Murcko scaffolds)
├── cross_validation/         CV strategies & scoring
├── model_evaluation/         Evaluation metrics
├── chemical_space_analysis/  Space analysis & visualization
├── tests/                    46 comprehensive tests
├── docs/                     Documentation
└── requirements.txt          Dependencies
```

## Installation

```bash
git clone https://github.com/kumaranu/ChemDiscoveryML.git
cd ChemDiscoveryML
pip install -r requirements.txt
```

## Documentation

- **[Getting Started](getting_started.md)** — Installation and first steps
- **[User Guide](guide/overview.md)** — Detailed documentation for each module
- **[Examples](examples/quick_start.md)** — Working code examples
- **[API Reference](api/qsar_models.md)** — Complete API documentation

## Related Projects

- **[MolecularDockingKit](https://github.com/kumaranu/MolecularDockingKit)** — Virtual-screening docking engine
- **MolecularDockingKit-App** — Interactive scientific UI (coming soon)
- **ChemistryDataPlatform** — Chemistry data ETL and APIs (coming soon)

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](contributing.md) for guidelines.

## License

MIT License — see [LICENSE](../LICENSE) for details.

## Citation

If you use ChemDiscoveryML in research, please cite:

```bibtex
@software{chemdiscoveryml,
  title={ChemDiscoveryML: A QSAR Platform for Drug Discovery},
  author={Kumar, Anu},
  year={2024},
  url={https://github.com/kumaranu/ChemDiscoveryML}
}
```

---

**Ready to build QSAR models?** Start with [Getting Started](getting_started.md)!
