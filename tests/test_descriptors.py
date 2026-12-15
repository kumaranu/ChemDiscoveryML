"""
Tests for descriptor generation.
"""

import pytest
import numpy as np
import pandas as pd
from rdkit import Chem
from qsar_models.descriptors import DescriptorCalculator


class TestDescriptorCalculator:
    """Test descriptor calculation functionality."""

    @pytest.fixture
    def sample_molecules(self):
        """Create sample molecules for testing."""
        smiles_list = ["CCO", "CC(C)O", "c1ccccc1", "CC(=O)O"]
        mols = [Chem.MolFromSmiles(smi) for smi in smiles_list]
        return mols

    @pytest.fixture
    def sample_smiles(self):
        """Create sample SMILES strings for testing."""
        return ["CCO", "CC(C)O", "c1ccccc1", "CC(=O)O"]

    def test_smiles_to_mol(self):
        """Test SMILES to molecule conversion."""
        mol = DescriptorCalculator.smiles_to_mol("CCO")
        assert mol is not None
        assert mol.GetNumAtoms() == 3

    def test_smiles_to_mol_invalid(self):
        """Test SMILES to molecule conversion with invalid SMILES."""
        mol = DescriptorCalculator.smiles_to_mol("INVALID_SMILES")
        assert mol is None

    def test_calculate_descriptors(self, sample_molecules):
        """Test descriptor calculation."""
        df = DescriptorCalculator.calculate_descriptors(sample_molecules)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(sample_molecules)
        assert "MolWeight" in df.columns
        assert "LogP" in df.columns
        assert "HBD" in df.columns

    def test_calculate_descriptors_values(self, sample_molecules):
        """Test that descriptor values are reasonable."""
        df = DescriptorCalculator.calculate_descriptors(sample_molecules)

        # Ethanol (CCO) should have specific properties
        assert df.iloc[0]["MolWeight"] > 40  # ~46
        assert df.iloc[0]["HBD"] > 0  # Has hydroxyl group
        assert df.iloc[0]["HBA"] > 0  # Has oxygen

    def test_calculate_fingerprints_morgan(self, sample_molecules):
        """Test Morgan fingerprint calculation."""
        fps = DescriptorCalculator.calculate_fingerprints(
            sample_molecules, fingerprint_type="morgan", nbits=1024
        )

        assert fps.shape == (len(sample_molecules), 1024)
        assert np.all((fps == 0) | (fps == 1))

    def test_calculate_fingerprints_maccs(self, sample_molecules):
        """Test MACCS fingerprint calculation."""
        fps = DescriptorCalculator.calculate_fingerprints(
            sample_molecules, fingerprint_type="maccs"
        )

        assert fps.shape[0] == len(sample_molecules)
        assert fps.shape[1] == 167  # MACCS has 167 bits

    def test_calculate_fingerprints_topological(self, sample_molecules):
        """Test topological fingerprint calculation."""
        fps = DescriptorCalculator.calculate_fingerprints(
            sample_molecules, fingerprint_type="topological"
        )

        assert fps.shape[0] == len(sample_molecules)
        assert fps.shape[1] > 0

    def test_calculate_from_smiles(self, sample_smiles):
        """Test descriptor and fingerprint calculation from SMILES."""
        descriptors, fingerprints = DescriptorCalculator.calculate_from_smiles(
            sample_smiles, fingerprint_type="morgan"
        )

        assert isinstance(descriptors, pd.DataFrame)
        assert len(descriptors) == len(sample_smiles)
        assert isinstance(fingerprints, np.ndarray)
        assert fingerprints.shape[0] == len(sample_smiles)

    def test_lipinski_violations(self):
        """Test Lipinski rule of five violations."""
        mol = Chem.MolFromSmiles("CCO")
        violations = DescriptorCalculator.lipinski_violations(mol)
        assert violations == 0  # Ethanol should have no violations

    def test_lipinski_violations_large_molecule(self):
        """Test Lipinski violations for large molecule."""
        # Create a large molecule that violates Lipinski's rule
        large_smiles = "CC" * 150  # Very long chain
        mol = Chem.MolFromSmiles(large_smiles)
        if mol is not None:
            violations = DescriptorCalculator.lipinski_violations(mol)
            assert violations > 0
