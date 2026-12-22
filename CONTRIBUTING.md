# Contributing to ChemDiscoveryML

We welcome contributions! Please follow these guidelines:

## Code Style

- Format code with `black`
- Lint with `flake8`
- Type-check with `mypy`

```bash
black qsar_models/ scaffold_splitting/ cross_validation/ model_evaluation/ chemical_space_analysis/
flake8 --max-line-length=100
mypy qsar_models/ --ignore-missing-imports
```

## Testing

Write tests for all new features. Run the test suite:

```bash
pytest tests/ -v --cov
```

GitHub Actions also runs the test suite on pushes and pull requests using Python 3.11.

## Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes and add tests
4. Run tests and linting locally
5. Commit with clear messages
6. Push to your fork
7. Open a pull request with a description

## Issues

- Report bugs with minimal reproducible examples
- Suggest enhancements with use-case details
- Link related issues and PRs

---

Thank you for contributing to ChemDiscoveryML!
