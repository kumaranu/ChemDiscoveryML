"""
Descriptor generation for molecular QSAR modeling.

Provides methods to calculate molecular descriptors and fingerprints
using RDKit for use in machine learning models.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Union
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem, Crippen, Lipinski
import warnings


class DescriptorCalculator:
    """Calculate molecular descriptors and fingerprints."""

    @staticmethod
    def smiles_to_mol(smiles: str) -> Union[Chem.Mol, None]:
        """
        Convert SMILES string to RDKit molecule object.

        Args:
            smiles: SMILES string representation of a molecule.

        Returns:
            RDKit Mol object or None if SMILES is invalid.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                warnings.warn(f"Invalid SMILES: {smiles}")
            return mol
        except Exception as e:
            warnings.warn(f"Error parsing SMILES {smiles}: {e}")
            return None

    @staticmethod
    def calculate_descriptors(molecules: List[Chem.Mol]) -> pd.DataFrame:
        """
        Calculate a comprehensive set of molecular descriptors.

        Args:
            molecules: List of RDKit Mol objects.

        Returns:
            DataFrame with descriptors as columns and molecules as rows.
        """
        descriptors_list = []

        for mol in molecules:
            if mol is None:
                descriptors_list.append({})
                continue

            desc_dict = {
                # Lipinski descriptors (drug-likeness)
                "MolWeight": Descriptors.MolWt(mol),
                "LogP": Crippen.MolLogP(mol),
                "HBD": Descriptors.NumHDonors(mol),
                "HBA": Descriptors.NumHAcceptors(mol),
                "RotBonds": Descriptors.NumRotatableBonds(mol),
                "RingCount": Descriptors.RingCount(mol),
                "AromaticRings": Descriptors.NumAromaticRings(mol),

                # Size and shape
                "TPSA": Descriptors.TPSA(mol),
                "MolFormula": Chem.rdMolDescriptors.CalcMolFormula(mol),

                # Complexity
                "BertzCT": Descriptors.BertzCT(mol),

                # Hydrogen count
                "NumHeavyAtoms": Descriptors.HeavyAtomCount(mol),
                "NumSaturatedRings": Descriptors.NumSaturatedRings(mol),
                "FractionCsp3": Descriptors.FractionCSP3(mol),
            }
            descriptors_list.append(desc_dict)

        df = pd.DataFrame(descriptors_list)
        return df

    @staticmethod
    def calculate_fingerprints(
        molecules: List[Chem.Mol],
        fingerprint_type: str = "morgan",
        radius: int = 2,
        nbits: int = 2048,
    ) -> np.ndarray:
        """
        Calculate molecular fingerprints.

        Args:
            molecules: List of RDKit Mol objects.
            fingerprint_type: Type of fingerprint ("morgan", "maccs", "topological").
            radius: Radius for Morgan fingerprints.
            nbits: Number of bits for fingerprints.

        Returns:
            Numpy array of shape (n_molecules, nbits).
        """
        fingerprints = []

        for mol in molecules:
            if mol is None:
                fingerprints.append(np.zeros(nbits))
                continue

            if fingerprint_type == "morgan":
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
            elif fingerprint_type == "maccs":
                from rdkit.Chem import MACCSkeys
                fp = MACCSkeys.GenMACCSKeys(mol)
                nbits = len(fp)
            elif fingerprint_type == "topological":
                fp = Chem.RDKFingerprint(mol, maxPath=5)
            else:
                raise ValueError(f"Unknown fingerprint type: {fingerprint_type}")

            fingerprints.append(np.array(fp))

        return np.array(fingerprints)

    @staticmethod
    def calculate_from_smiles(
        smiles_list: List[str],
        fingerprint_type: str = "morgan",
        include_descriptors: bool = True,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Calculate descriptors and fingerprints from SMILES strings.

        Args:
            smiles_list: List of SMILES strings.
            fingerprint_type: Type of fingerprint to calculate.
            include_descriptors: Whether to include descriptors DataFrame.

        Returns:
            Tuple of (descriptors DataFrame, fingerprints array).
        """
        molecules = [DescriptorCalculator.smiles_to_mol(smi) for smi in smiles_list]

        descriptors = DescriptorCalculator.calculate_descriptors(molecules)
        fingerprints = DescriptorCalculator.calculate_fingerprints(
            molecules, fingerprint_type=fingerprint_type
        )

        return descriptors, fingerprints

    @staticmethod
    def lipinski_violations(mol: Chem.Mol) -> int:
        """
        Count Lipinski's Rule of Five violations.

        Args:
            mol: RDKit Mol object.

        Returns:
            Number of Lipinski violations (0-4).
        """
        violations = 0
        if Descriptors.MolWt(mol) > 500:
            violations += 1
        if Crippen.MolLogP(mol) > 5:
            violations += 1
        if Descriptors.NumHDonors(mol) > 5:
            violations += 1
        if Descriptors.NumHAcceptors(mol) > 10:
            violations += 1
        return violations
