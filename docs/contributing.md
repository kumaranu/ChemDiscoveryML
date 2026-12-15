# Contributing to ChemDiscoveryML

We welcome contributions! This guide explains how to contribute code, documentation, and ideas.

## Code of Conduct

- Be respectful and inclusive
- Focus on the science and code quality
- Help others learn and grow
- Report issues constructively

## Development Setup

### 1. Clone the Repository

```bash
git clone https://github.com/kumaranu/ChemDiscoveryML.git
cd ChemDiscoveryML
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Development Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Tests

```bash
pytest tests/ -v
```

All tests should pass before you start contributing.

## Types of Contributions

### Bug Fixes

Found a bug? Here's how to report and fix it:

1. **Search existing issues** to avoid duplicates
2. **Open an issue** with:
   - Description of the bug
   - Steps to reproduce
   - Expected vs actual behavior
   - Python/library versions
3. **Create a branch**: `git checkout -b fix/issue-description`
4. **Write a test** that fails without your fix
5. **Fix the bug** and verify the test passes
6. **Submit a PR** with reference to the issue

### New Features

Want to add a new feature?

1. **Open an issue first** to discuss with maintainers
   - Explain the use case
   - Propose implementation approach
2. **Get feedback** before writing code
3. **Create a branch**: `git checkout -b feature/new-feature`
4. **Write tests** for new functionality
5. **Add documentation** (docstrings + user guide)
6. **Submit a PR** with detailed description

### Documentation

Improvements to docs are always welcome!

- Fix typos or unclear explanations
- Add examples
- Improve code comments
- Translate to other languages
- Add new guides

**To contribute docs:**

1. Create a branch: `git checkout -b docs/improvement`
2. Edit markdown files in `docs/`
3. Test locally: `mkdocs serve`
4. Submit a PR

## Coding Standards

### Python Style

Follow [PEP 8](https://pep8.org/):

```python
# Good
def calculate_descriptors(smiles_list, fingerprint_type="morgan"):
    """Calculate molecular descriptors.
    
    Args:
        smiles_list: List of SMILES strings
        fingerprint_type: Type of fingerprint ("morgan", "maccs", "topological")
    
    Returns:
        Tuple of (descriptors, fingerprints) as numpy arrays
    """
    pass

# Bad
def calc_desc(x,y):
    # calculate
    pass
```

### Docstrings

Use Google-style docstrings:

```python
def cross_validate_regression(model, X, y, cv_indices):
    """Perform k-fold cross-validation for regression.
    
    Args:
        model: Trained regression model with predict() method
        X: Feature matrix (n_samples, n_features)
        y: Target values (n_samples,)
        cv_indices: List of (train_idx, test_idx) tuples
    
    Returns:
        Dictionary with keys:
            - R2: List of R² scores per fold
            - RMSE: List of RMSE values per fold
            - mean_R2: Mean cross-validation R²
            - std_R2: Standard deviation of R²
    
    Example:
        >>> cv_indices = get_kfold_indices(X, n_splits=5)
        >>> results = cross_validate_regression(model, X, y, cv_indices)
        >>> print(f"Q² = {results['mean_R2']:.3f}")
    """
    pass
```

### Type Hints (Optional but Encouraged)

```python
from typing import List, Tuple, Optional
import numpy as np

def calculate_from_smiles(
    smiles_list: List[str],
    fingerprint_type: str = "morgan"
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate descriptors and fingerprints from SMILES."""
    pass
```

## Testing

### Write Tests for New Features

```python
# tests/test_new_feature.py
import pytest
import numpy as np
from new_module import new_function

class TestNewFeature:
    def test_basic_case(self):
        """Test with simple input."""
        result = new_function([1, 2, 3])
        assert result == expected
    
    def test_edge_case(self):
        """Test edge case."""
        result = new_function([])
        assert result is None or result == []
    
    def test_raises_error_on_invalid_input(self):
        """Test error handling."""
        with pytest.raises(ValueError):
            new_function(invalid_input)
```

### Run Tests Locally

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_descriptors.py -v

# Run with coverage
pytest tests/ --cov=qsar_models --cov-report=html
```

## Git Workflow

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
```

Branch naming:
- `feature/xyz` — new feature
- `fix/xyz` — bug fix
- `docs/xyz` — documentation
- `refactor/xyz` — code cleanup

### 2. Make Changes

Write code, add tests, update docs.

### 3. Commit with Clear Messages

```bash
git add .
git commit -m "Brief description of changes

Longer description if needed. Explain WHY, not just WHAT.

Fixes #123"
```

Commit message tips:
- Use imperative mood: "Add feature" not "Added feature"
- Keep subject line ≤ 50 characters
- Reference issues: "Fixes #123"

### 4. Push to Your Fork

```bash
git push origin feature/your-feature-name
```

### 5. Open a Pull Request

On GitHub, create a PR with:
- Clear title: "Add cross-validation support"
- Description of changes
- Reference to related issues
- Explanation of testing done

## Pull Request Checklist

Before submitting a PR:

- [ ] Code follows PEP 8 style guidelines
- [ ] All tests pass: `pytest tests/ -v`
- [ ] New tests written for new features
- [ ] Docstrings added/updated
- [ ] Documentation updated (if needed)
- [ ] No debug print statements left
- [ ] Commit messages are clear
- [ ] No unrelated changes mixed in

## Documentation

### Local Documentation Preview

```bash
# Install mkdocs (usually done in requirements.txt)
pip install mkdocs mkdocs-material

# Serve locally
mkdocs serve

# Visit http://localhost:8000
```

### Edit Documentation

- User guides: `docs/guide/`
- Examples: `docs/examples/`
- API reference: `docs/api/`
- Configuration: `mkdocs.yml`

### Add a New Guide

1. Create `docs/guide/new_guide.md`
2. Add content using markdown
3. Update `mkdocs.yml` navigation
4. Test locally: `mkdocs serve`
5. Submit PR

Example structure:

```markdown
# My New Guide

## Overview

Explain what this guide covers.

## Basic Usage

Show simple example.

## Advanced Usage

Show complex example.

## Common Issues

Q&A section.

## See Also

Links to related docs.
```

## Reporting Issues

Found a problem? Open an issue on GitHub:

**Include:**
- Python version: `python --version`
- Library versions: `pip list | grep -E "rdkit|scikit|xgboost"`
- Error message (full traceback)
- Minimal code to reproduce
- Expected vs actual behavior

**Example issue:**

```
Title: "DescriptorCalculator fails on aromatic molecules"

Description:
When calculating descriptors for aromatic SMILES, I get an error:

```
Error: FractionCSP3 not found
```

Steps to reproduce:
```python
from qsar_models.descriptors import DescriptorCalculator
result = DescriptorCalculator.calculate_from_smiles(["c1ccccc1"])
```

Environment:
- Python 3.9.1
- rdkit 2023.03.3
- scikit-learn 1.2.0
```

## Reviewers Will Check

- **Correctness**: Does it work as intended?
- **Testing**: Are tests comprehensive?
- **Documentation**: Is it clear and complete?
- **Style**: Does it follow conventions?
- **Performance**: Is it efficient?
- **Compatibility**: Does it break existing code?

Be open to feedback and suggestions!

## Merge Requirements

Your PR will be merged when:

- [ ] All CI tests pass
- [ ] At least one maintainer approves
- [ ] No unresolved discussions
- [ ] Code follows standards
- [ ] Documentation is complete

## Questions?

- **GitHub Issues** — For bug reports and feature requests
- **GitHub Discussions** — For general questions
- **Email** — Contact maintainers directly

## Code of Merit

We follow a **merit-based** contribution model:

- Everyone's contributions are valued
- Quality matters more than quantity
- First-time contributors get extra support
- Good faith mistakes are OK; we learn together

## License

By contributing, you agree that your code will be licensed under the same license as the project (MIT).

---

Thank you for contributing to ChemDiscoveryML! 🙏

**Happy coding!** 🚀
