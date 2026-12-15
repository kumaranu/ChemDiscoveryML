"""
Cross-validation strategies and scoring for QSAR models.

Provides advanced cross-validation methods including stratified k-fold,
scaffold-based k-fold, and custom scoring functions.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Callable, Union
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
)
import warnings


class CrossValidationStrategy:
    """Cross-validation strategies for QSAR models."""

    @staticmethod
    def scaffold_kfold_indices(
        scaffolds: np.ndarray,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate k-fold indices respecting scaffold grouping.

        Args:
            scaffolds: Array of scaffold identifiers for each sample.
            n_splits: Number of folds.
            random_state: Random seed.

        Returns:
            List of (train_idx, test_idx) tuples.
        """
        unique_scaffolds = np.unique(scaffolds)
        n_scaffolds = len(unique_scaffolds)

        if n_scaffolds < n_splits:
            warnings.warn(
                f"Number of scaffolds ({n_scaffolds}) less than n_splits ({n_splits})"
            )
            n_splits = n_scaffolds

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        fold_indices = []

        # Create a mapping of scaffolds to fold
        scaffold_to_fold = {}
        for fold_idx, (train_scaffolds, test_scaffolds) in enumerate(
            kf.split(unique_scaffolds)
        ):
            test_scaffold_set = set(unique_scaffolds[test_scaffolds])
            for scaffold in test_scaffold_set:
                scaffold_to_fold[scaffold] = fold_idx

        # Assign samples to folds based on their scaffold
        sample_folds = np.array([scaffold_to_fold[s] for s in scaffolds])

        # Generate train/test indices for each fold
        for fold_idx in range(n_splits):
            train_idx = np.where(sample_folds != fold_idx)[0]
            test_idx = np.where(sample_folds == fold_idx)[0]
            fold_indices.append((train_idx, test_idx))

        return fold_indices

    @staticmethod
    def stratified_kfold(
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate stratified k-fold indices.

        Args:
            X: Feature array.
            y: Target values.
            n_splits: Number of folds.
            random_state: Random seed.

        Returns:
            List of (train_idx, test_idx) tuples.
        """
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(skf.split(X, y))

    @staticmethod
    def repeated_stratified_kfold(
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5,
        n_repeats: int = 3,
        random_state: int = 42,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate repeated stratified k-fold indices.

        Args:
            X: Feature array.
            y: Target values.
            n_splits: Number of folds.
            n_repeats: Number of repeats.
            random_state: Random seed.

        Returns:
            List of (train_idx, test_idx) tuples.
        """
        from sklearn.model_selection import RepeatedStratifiedKFold

        rskf = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state,
        )
        return list(rskf.split(X, y))


class ModelScorer:
    """Scoring functions for regression and classification models."""

    @staticmethod
    def regression_scores(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calculate regression metrics.

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            Dictionary of metric names and values.
        """
        scores = {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred),
        }

        # RMSLE (only for positive values)
        if np.all(y_true > 0) and np.all(y_pred > 0):
            scores["RMSLE"] = np.sqrt(
                mean_squared_error(np.log(y_true), np.log(y_pred))
            )

        return scores

    @staticmethod
    def classification_scores(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray = None,
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_pred_proba: Predicted probabilities (for AUC).

        Returns:
            Dictionary of metric names and values.
        """
        scores = {
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
        }

        if y_pred_proba is not None:
            scores["AUC"] = roc_auc_score(y_true, y_pred_proba)

        return scores

    @staticmethod
    def cross_validate_regression(
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv_indices: List[Tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:
        """
        Cross-validate a regression model.

        Args:
            model: Scikit-learn regression model.
            X: Feature array.
            y: Target values.
            cv_indices: List of (train_idx, test_idx) tuples.

        Returns:
            DataFrame with fold results.
        """
        results = []

        for fold_idx, (train_idx, test_idx) in enumerate(cv_indices):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            scores = ModelScorer.regression_scores(y_test, y_pred)
            scores["fold"] = fold_idx
            results.append(scores)

        return pd.DataFrame(results)

    @staticmethod
    def cross_validate_classification(
        model,
        X: np.ndarray,
        y: np.ndarray,
        cv_indices: List[Tuple[np.ndarray, np.ndarray]],
    ) -> pd.DataFrame:
        """
        Cross-validate a classification model.

        Args:
            model: Scikit-learn classification model.
            X: Feature array.
            y: Target values.
            cv_indices: List of (train_idx, test_idx) tuples.

        Returns:
            DataFrame with fold results.
        """
        results = []

        for fold_idx, (train_idx, test_idx) in enumerate(cv_indices):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba")
                else None
            )

            scores = ModelScorer.classification_scores(y_test, y_pred, y_pred_proba)
            scores["fold"] = fold_idx
            results.append(scores)

        return pd.DataFrame(results)
