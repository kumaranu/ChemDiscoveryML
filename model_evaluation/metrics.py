"""
Model evaluation metrics for QSAR models.

Provides comprehensive evaluation functions including ROC curves,
enrichment factors, and calibration analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Union
from sklearn.metrics import (
    auc,
    roc_curve,
    confusion_matrix,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)
import warnings


class RegressionEvaluator:
    """Evaluate regression models."""

    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """
        Comprehensive regression evaluation.

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            Dictionary of evaluation metrics.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        residuals = y_true - y_pred

        metrics = {
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "RMSLE": np.sqrt(np.mean(np.log1p(residuals**2))),
            "R2": r2_score(y_true, y_pred),
            "Max_Error": np.max(np.abs(residuals)),
            "Mean_Residual": np.mean(residuals),
            "Std_Residual": np.std(residuals),
        }

        return metrics

    @staticmethod
    def q2_cv(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Q² (predictive power for cross-validation).

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            Q² score.
        """
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - (ss_res / ss_tot)


class ClassificationEvaluator:
    """Evaluate classification models."""

    @staticmethod
    def roc_auc_analysis(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Analyze ROC curve and calculate AUC.

        Args:
            y_true: True binary labels.
            y_pred_proba: Predicted probabilities.

        Returns:
            Dictionary with AUC and ROC curve coordinates.
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        auc_score = auc(fpr, tpr)

        return {
            "AUC": auc_score,
            "FPR": fpr,
            "TPR": tpr,
            "Thresholds": thresholds,
        }

    @staticmethod
    def enrichment_factor(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        percentile: float = 0.1,
    ) -> float:
        """
        Calculate enrichment factor at given percentile.

        Enrichment factor = (% actives in top X%) / (% actives overall)

        Args:
            y_true: True binary labels.
            y_pred_proba: Predicted probabilities.
            percentile: Percentile threshold (e.g., 0.1 for top 10%).

        Returns:
            Enrichment factor.
        """
        # Sort by predicted probability (descending)
        sorted_idx = np.argsort(-y_pred_proba)
        sorted_y = y_true[sorted_idx]

        # Identify top X%
        cutoff_idx = int(np.ceil(len(y_true) * percentile))
        top_actives = np.sum(sorted_y[:cutoff_idx])

        # Calculate enrichment
        total_actives = np.sum(y_true)
        expected_actives = total_actives * percentile

        enrichment = top_actives / expected_actives if expected_actives > 0 else 0

        return enrichment

    @staticmethod
    def bedroc(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        alpha: float = 0.1,
    ) -> float:
        """
        Calculate BEDROC (Boltzmann Enhanced Discrimination ROC).

        Args:
            y_true: True binary labels.
            y_pred_proba: Predicted probabilities.
            alpha: Early recognition parameter (default 0.1).

        Returns:
            BEDROC score (-inf to 1).
        """
        # Sort by predicted probability (descending)
        sorted_idx = np.argsort(-y_pred_proba)
        sorted_y = y_true[sorted_idx]

        # Total actives and inactives
        n_actives = np.sum(y_true)
        n_inactives = len(y_true) - n_actives

        # Rank-order distribution of actives
        active_ranks = np.where(sorted_y == 1)[0] + 1

        # Calculate BEDROC
        sum_term = np.sum(np.exp(-alpha * active_ranks / len(y_true)))
        exp_sum = n_actives * (
            1 - np.exp(-alpha)
        ) / (np.exp(-alpha / (1 - alpha)) - np.exp(-alpha))

        bedroc_score = (sum_term - exp_sum) / (n_actives - exp_sum)

        return max(min(bedroc_score, 1.0), -1.0)

    @staticmethod
    def confusion_matrix_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, float]:
        """
        Calculate metrics from confusion matrix.

        Args:
            y_true: True binary labels.
            y_pred: Predicted binary labels.

        Returns:
            Dictionary with sensitivity, specificity, and other metrics.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # Recall
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1 = (
            2 * (precision * sensitivity) / (precision + sensitivity)
            if (precision + sensitivity) > 0
            else 0
        )
        mcc = (
            (tp * tn - fp * fn)
            / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            if ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) > 0
            else 0
        )

        return {
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "Precision": precision,
            "F1": f1,
            "MCC": mcc,
        }


class CalibrationAnalyzer:
    """Analyze model calibration."""

    @staticmethod
    def expected_calibration_error(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
        n_bins: int = 10,
    ) -> float:
        """
        Calculate Expected Calibration Error (ECE).

        Args:
            y_true: True binary labels.
            y_pred_proba: Predicted probabilities.
            n_bins: Number of bins for calibration.

        Returns:
            ECE score.
        """
        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_indices = np.digitize(y_pred_proba, bin_edges) - 1
        bin_indices = np.clip(bin_indices, 0, n_bins - 1)

        ece = 0
        for bin_idx in range(n_bins):
            mask = bin_indices == bin_idx
            if np.sum(mask) == 0:
                continue

            avg_pred = np.mean(y_pred_proba[mask])
            acc = np.mean(y_true[mask])
            ece += np.abs(avg_pred - acc) * np.sum(mask) / len(y_true)

        return ece

    @staticmethod
    def max_calibration_error(
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> float:
        """
        Calculate Maximum Calibration Error (MCE).

        Args:
            y_true: True binary labels.
            y_pred_proba: Predicted probabilities.

        Returns:
            MCE score.
        """
        # Sort by probability and calculate running accuracy
        sorted_idx = np.argsort(y_pred_proba)
        sorted_y = y_true[sorted_idx]
        sorted_proba = y_pred_proba[sorted_idx]

        mce = 0
        for i in range(1, len(y_true)):
            avg_pred = np.mean(sorted_proba[:i])
            acc = np.mean(sorted_y[:i])
            mce = max(mce, np.abs(avg_pred - acc))

        return mce
