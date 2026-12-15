"""
Scaffold-aware dataset splitting for QSAR modeling.

Implements Murcko scaffold-based splitting to prevent data leakage
by ensuring structurally similar compounds are grouped together.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Union
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split
import warnings


class ScaffoldSplitter:
    """Split datasets using Murcko scaffolds."""

    @staticmethod
    def get_scaffold(mol: Union[Chem.Mol, str]) -> str:
        """
        Extract the Murcko scaffold from a molecule.

        Args:
            mol: RDKit Mol object or SMILES string.

        Returns:
            SMILES string of the scaffold.
        """
        if isinstance(mol, str):
            mol = Chem.MolFromSmiles(mol)
            if mol is None:
                return ""

        try:
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            return Chem.MolToSmiles(scaffold)
        except Exception as e:
            warnings.warn(f"Error extracting scaffold: {e}")
            return ""

    @staticmethod
    def group_by_scaffold(
        molecules: Union[List[Chem.Mol], List[str], np.ndarray],
    ) -> Dict[str, List[int]]:
        """
        Group molecule indices by their Murcko scaffold.

        Args:
            molecules: List of RDKit Mol objects, SMILES strings, or indices.

        Returns:
            Dictionary mapping scaffold SMILES to list of molecule indices.
        """
        scaffold_groups = {}

        for idx, mol in enumerate(molecules):
            scaffold = ScaffoldSplitter.get_scaffold(mol)
            if scaffold not in scaffold_groups:
                scaffold_groups[scaffold] = []
            scaffold_groups[scaffold].append(idx)

        return scaffold_groups

    @staticmethod
    def split_by_scaffold(
        molecules: Union[List[Chem.Mol], List[str]],
        y: np.ndarray = None,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Union[Tuple[List[int], List[int]], Tuple[Tuple, Tuple]]:
        """
        Split dataset using Murcko scaffolds.

        Ensures that molecules with the same scaffold are grouped together.

        Args:
            molecules: List of RDKit Mol objects or SMILES strings.
            y: Optional target values for stratification.
            test_size: Fraction of data for test set.
            random_state: Random seed for reproducibility.

        Returns:
            Tuple of (train_indices, test_indices) or
            ((train_X, train_y), (test_X, test_y)) if y is provided.
        """
        scaffold_groups = ScaffoldSplitter.group_by_scaffold(molecules)
        scaffolds = list(scaffold_groups.keys())
        scaffold_indices = list(range(len(scaffolds)))

        # Split scaffolds, not individual molecules
        train_scaffolds, test_scaffolds = train_test_split(
            scaffold_indices,
            test_size=test_size,
            random_state=random_state,
        )

        train_indices = []
        test_indices = []

        for s_idx in train_scaffolds:
            train_indices.extend(scaffold_groups[scaffolds[s_idx]])

        for s_idx in test_scaffolds:
            test_indices.extend(scaffold_groups[scaffolds[s_idx]])

        if y is None:
            return train_indices, test_indices

        # Return as tuples with y if provided
        y = np.asarray(y)
        return (
            (np.arange(len(molecules))[train_indices], y[train_indices]),
            (np.arange(len(molecules))[test_indices], y[test_indices]),
        )

    @staticmethod
    def scaffold_analysis(molecules: Union[List[Chem.Mol], List[str]]) -> pd.DataFrame:
        """
        Analyze scaffold distribution in a dataset.

        Args:
            molecules: List of RDKit Mol objects or SMILES strings.

        Returns:
            DataFrame with scaffold statistics.
        """
        scaffold_groups = ScaffoldSplitter.group_by_scaffold(molecules)

        analysis = pd.DataFrame(
            {
                "scaffold": list(scaffold_groups.keys()),
                "count": [len(indices) for indices in scaffold_groups.values()],
            }
        )

        analysis["percentage"] = (analysis["count"] / len(molecules)) * 100
        analysis = analysis.sort_values("count", ascending=False).reset_index(
            drop=True
        )

        return analysis


class TimeSeriesSplitter:
    """Split data based on temporal order (for time-series data)."""

    @staticmethod
    def split_time_series(
        X: np.ndarray,
        y: np.ndarray = None,
        test_size: float = 0.2,
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[Tuple, Tuple]]:
        """
        Split data respecting temporal order.

        Args:
            X: Feature array ordered by time.
            y: Optional target values.
            test_size: Fraction of data for test set.

        Returns:
            Tuple of train and test sets.
        """
        split_idx = int(len(X) * (1 - test_size))

        if y is None:
            return X[:split_idx], X[split_idx:]

        return (X[:split_idx], y[:split_idx]), (X[split_idx:], y[split_idx:])


class GroupSplitter:
    """Split data with constraints to keep groups together."""

    @staticmethod
    def split_by_group(
        X: np.ndarray,
        y: np.ndarray,
        groups: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Tuple[Tuple, Tuple]:
        """
        Split data ensuring groups are not split.

        Args:
            X: Feature array.
            y: Target values.
            groups: Group labels for each sample.
            test_size: Fraction of data for test set.
            random_state: Random seed.

        Returns:
            Tuple of ((train_X, train_y), (test_X, test_y)).
        """
        from sklearn.model_selection import GroupShuffleSplit

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state,
        )

        train_idx, test_idx = next(splitter.split(X, y, groups))

        return (X[train_idx], y[train_idx]), (X[test_idx], y[test_idx])
