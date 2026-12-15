# ChemDiscoveryML

A machine-learning QSAR platform for predicting molecular properties and prioritizing compounds for drug discovery.

## Overview

ChemDiscoveryML provides a comprehensive ML/QSAR workflow that complements the [MolecularDockingKit](https://github.com/kumaranu/MolecularDockingKit) virtual-screening engine. This repository focuses on:

- **Descriptor and fingerprint generation** from molecular structures
- **Scaffold-aware train/test splits** to prevent data leakage
- **QSAR model training** with scikit-learn and XGBoost
- **Cross-validation** strategies for robust performance estimation
- **Calibration and uncertainty quantification** for predictions
- **Feature importance analysis** to understand model drivers
- **Model registry and versioning** for reproducibility
- **Baseline versus ML comparisons** for benchmarking

## Repository Structure

```
ChemDiscoveryML/
├── qsar_models/              QSAR model definitions and training
├── scaffold_splitting/       Scaffold-aware dataset splitting
├── cross_validation/         Cross-validation strategies and metrics
├── model_evaluation/         Model evaluation, ROC-AUC, enrichment
├── chemical_space_analysis/  Molecular space visualization and analysis
├── tests/                    Unit and integration tests
├── data/                     Example datasets and case studies
├── docs/                     Documentation and tutorials
└── requirements.txt          Python dependencies
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Example: Train a QSAR Model

```python
from qsar_models import train_qsar_model
from scaffold_splitting import split_by_scaffold

# Load your data
molecules, properties = load_dataset('data/example_data.csv')

# Split data scaffold-aware
train, test = split_by_scaffold(molecules, properties, test_size=0.2)

# Train QSAR model
model = train_qsar_model(train, model_type='xgboost')

# Evaluate
from model_evaluation import evaluate_model
metrics = evaluate_model(model, test)
print(metrics)
```

## Key Features

### 🔬 Scaffold-Aware Splitting
Prevents data leakage by ensuring similar compounds are not split between train and test sets.

### 📊 Cross-Validation Strategies
- k-fold with stratification
- Time-series splits for sequential data
- Group k-fold for related compounds

### 🎯 Model Evaluation Metrics
- Regression: MAE, RMSE, R², RMSLE
- Classification: AUC-ROC, precision, recall, enrichment factor
- Calibration: Expected Calibration Error (ECE)

### 🧪 Feature Importance
Understand which descriptors drive predictions:
- SHAP values for model-agnostic explanations
- Permutation importance
- Tree-based feature importance

### 🗂️ Model Registry
Version, track, and compare trained models with metadata and provenance.

## Documentation

- [Getting Started](docs/getting_started.md)
- [Data Preparation Guide](docs/data_preparation.md)
- [QSAR Model Training](docs/qsar_training.md)
- [Cross-Validation Tutorial](docs/cross_validation.md)
- [Chemical Space Analysis](docs/chemical_space.md)
- [API Reference](docs/api_reference.md)

## Contributing

Contributions welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License — see [LICENSE](LICENSE) for details.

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

## Related Projects

- **[MolecularDockingKit](https://github.com/kumaranu/MolecularDockingKit)** — Virtual-screening docking engine
- **MolecularDockingKit-App** — Interactive scientific UI
- **ChemistryDataPlatform** — Chemistry data ETL and APIs

---

For questions, issues, or discussions, please open an issue on GitHub.
