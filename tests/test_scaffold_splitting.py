"""
Tests for scaffold splitting.
"""

import pytest
import numpy as np
import pandas as pd
from rdkit import Chem
from scaffold_splitting.split_strategy import ScaffoldSplitter, TimeSeriesSplitter


class TestScaffoldSplitter:
    """Test scaffold-based splitting functionality."""

    @pytest.fixture
    def sample_smiles(self):
        """Create sample SMILES with similar scaffolds."""
        return [
            "c1ccccc1",  # benzene - scaffold 1
            "Cc1ccccc1",  # toluene - scaffold 1
            "CCc1ccccc1",  # ethylbenzene - scaffold 1
            "c1cccnc1",  # pyridine - scaffold 2
            "Cc1cccnc1",  # methylpyridine - scaffold 2
            "CCc1cccnc1",  # ethylpyridine - scaffold 2
        ]

    @pytest.fixture
    def sample_molecules(self, sample_smiles):
        """Convert SMILES to molecules."""
        return [Chem.MolFromSmiles(smi) for smi in sample_smiles]

    def test_get_scaffold(self):
        """Test scaffold extraction."""
        mol = Chem.MolFromSmiles("Cc1ccccc1")
        scaffold = ScaffoldSplitter.get_scaffold(mol)
        assert scaffold == "c1ccccc1"

    def test_get_scaffold_from_smiles(self):
        """Test scaffold extraction from SMILES string."""
        scaffold = ScaffoldSplitter.get_scaffold("Cc1ccccc1")
        assert scaffold == "c1ccccc1"

    def test_get_scaffold_invalid(self):
        """Test scaffold extraction with invalid molecule."""
        scaffold = ScaffoldSplitter.get_scaffold("INVALID")
        assert scaffold == ""

    def test_group_by_scaffold(self, sample_molecules):
        """Test grouping molecules by scaffold."""
        groups = ScaffoldSplitter.group_by_scaffold(sample_molecules)

        assert isinstance(groups, dict)
        assert len(groups) == 2  # Two different scaffolds

    def test_group_by_scaffold_counts(self, sample_molecules):
        """Test that scaffold groups have correct counts."""
        groups = ScaffoldSplitter.group_by_scaffold(sample_molecules)

        # Should have 3 benzene derivatives and 3 pyridine derivatives
        counts = sorted([len(v) for v in groups.values()])
        assert counts == [3, 3]

    def test_split_by_scaffold(self, sample_molecules):
        """Test scaffold-based splitting."""
        train_idx, test_idx = ScaffoldSplitter.split_by_scaffold(
            sample_molecules, test_size=0.33, random_state=42
        )

        # No overlap between train and test
        assert len(set(train_idx) & set(test_idx)) == 0

        # Together they should cover all samples
        assert len(set(train_idx) | set(test_idx)) == len(sample_molecules)

    def test_split_by_scaffold_with_target(self, sample_molecules):
        """Test scaffold-based splitting with target values."""
        y = np.array([1, 2, 3, 4, 5, 6])

        (train_X, train_y), (test_X, test_y) = ScaffoldSplitter.split_by_scaffold(
            sample_molecules, y=y, test_size=0.33
        )

        assert len(train_X) == len(train_y)
        assert len(test_X) == len(test_y)

    def test_scaffold_analysis(self, sample_molecules):
        """Test scaffold analysis."""
        analysis = ScaffoldSplitter.scaffold_analysis(sample_molecules)

        assert isinstance(analysis, pd.DataFrame)
        assert "scaffold" in analysis.columns
        assert "count" in analysis.columns
        assert "percentage" in analysis.columns
        assert len(analysis) == 2  # Two scaffolds

    def test_scaffold_analysis_sums_to_100(self, sample_molecules):
        """Test that scaffold percentages sum to 100."""
        import pandas as pd

        analysis = ScaffoldSplitter.scaffold_analysis(sample_molecules)
        assert abs(analysis["percentage"].sum() - 100.0) < 0.01


class TestTimeSeriesSplitter:
    """Test time-series splitting functionality."""

    @pytest.fixture
    def time_series_data(self):
        """Create sample time-series data."""
        X = np.arange(100).reshape(100, 1)
        y = np.arange(100)
        return X, y

    def test_split_time_series(self, time_series_data):
        """Test time-series splitting."""
        X, y = time_series_data

        X_train, X_test = TimeSeriesSplitter.split_time_series(X, test_size=0.2)

        assert len(X_train) == 80
        assert len(X_test) == 20
        # Train comes before test chronologically
        assert np.all(X_train) < np.all(X_test)

    def test_split_time_series_with_target(self, time_series_data):
        """Test time-series splitting with target."""
        X, y = time_series_data

        (X_train, y_train), (X_test, y_test) = TimeSeriesSplitter.split_time_series(
            X, y, test_size=0.2
        )

        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
