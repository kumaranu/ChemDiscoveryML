# Getting Started with ChemDiscoveryML

This guide walks you through the basic setup and first steps with ChemDiscoveryML.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/kumaranu/ChemDiscoveryML.git
cd ChemDiscoveryML
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Verify Installation

Run the test suite to confirm everything is working:

```bash
pytest tests/ -v
```

## Project Structure

- **qsar_models/** — QSAR model definitions and training pipelines
- **scaffold_splitting/** — Scaffold-aware dataset splitting
- **cross_validation/** — Cross-validation strategies
- **model_evaluation/** — Evaluation metrics and reporting
- **chemical_space_analysis/** — Molecular space visualization
- **data/** — Example datasets and case studies
- **docs/** — Documentation and tutorials
- **tests/** — Unit and integration tests

## Next Steps

1. Read [Data Preparation Guide](data_preparation.md) to understand input formats
2. Try the [QSAR Model Training](qsar_training.md) tutorial
3. Explore [Cross-Validation Strategies](cross_validation.md)
4. Analyze molecular space with [Chemical Space Analysis](chemical_space.md)

## Common Tasks

### Generate Molecular Descriptors

```python
from qsar_models import descriptor_generator
from rdkit import Chem

smiles_list = ["CCO", "CC(C)O", "c1ccccc1"]
molecules = [Chem.MolFromSmiles(smi) for smi in smiles_list]

descriptors = descriptor_generator.calculate_descriptors(molecules)
print(descriptors)
```

### Split Data by Scaffold

```python
from scaffold_splitting import split_strategy

train, test = split_strategy.split_by_scaffold(molecules, properties, test_size=0.2)
```

### Train a QSAR Model

```python
from qsar_models import train_model

model = train_model.train_xgboost(train_X, train_y)
predictions = model.predict(test_X)
```

## Documentation

- [API Reference](api_reference.md)
- [Data Formats](data_preparation.md)
- [Model Registry](model_registry.md)

## Troubleshooting

### RDKit Installation Issues

RDKit can sometimes be tricky to install. If you encounter issues:

```bash
# Try conda instead
conda install -c conda-forge rdkit

# Or use the PyPI version
pip install rdkit-pypi
```

### Dependency Conflicts

If you have dependency conflicts, try:

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --force-reinstall
```

## Support

- 📖 Read the [docs/](../docs/) directory for detailed guides
- 🐛 Report issues on [GitHub Issues](https://github.com/kumaranu/ChemDiscoveryML/issues)
- 💬 Discuss in [GitHub Discussions](https://github.com/kumaranu/ChemDiscoveryML/discussions)

---

Happy modeling! 🧪
