"""
Tests for model evaluation metrics.
"""

import pytest
import numpy as np
import pandas as pd
from model_evaluation.metrics import (
    RegressionEvaluator,
    ClassificationEvaluator,
    CalibrationAnalyzer,
)


class TestRegressionEvaluator:
    """Test regression evaluation metrics."""

    @pytest.fixture
    def perfect_predictions(self):
        """Create perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        return y_true, y_pred

    @pytest.fixture
    def imperfect_predictions(self):
        """Create imperfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.2, 2.9, 4.1, 4.8])
        return y_true, y_pred

    def test_evaluate_perfect(self, perfect_predictions):
        """Test evaluation with perfect predictions."""
        y_true, y_pred = perfect_predictions
        metrics = RegressionEvaluator.evaluate(y_true, y_pred)

        assert metrics["MAE"] == pytest.approx(0.0)
        assert metrics["RMSE"] == pytest.approx(0.0)
        assert metrics["R2"] == pytest.approx(1.0)

    def test_evaluate_imperfect(self, imperfect_predictions):
        """Test evaluation with imperfect predictions."""
        y_true, y_pred = imperfect_predictions
        metrics = RegressionEvaluator.evaluate(y_true, y_pred)

        assert metrics["MAE"] > 0
        assert metrics["RMSE"] > 0
        assert 0 < metrics["R2"] < 1

    def test_q2_cv_perfect(self, perfect_predictions):
        """Test Q² score with perfect predictions."""
        y_true, y_pred = perfect_predictions
        q2 = RegressionEvaluator.q2_cv(y_true, y_pred)

        assert q2 == pytest.approx(1.0)

    def test_q2_cv_imperfect(self, imperfect_predictions):
        """Test Q² score with imperfect predictions."""
        y_true, y_pred = imperfect_predictions
        q2 = RegressionEvaluator.q2_cv(y_true, y_pred)

        assert 0 < q2 < 1


class TestClassificationEvaluator:
    """Test classification evaluation metrics."""

    @pytest.fixture
    def binary_predictions(self):
        """Create binary classification predictions."""
        y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
        y_pred_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.95, 0.3, 0.7, 0.15])
        y_pred = (y_pred_proba > 0.5).astype(int)
        return y_true, y_pred, y_pred_proba

    def test_roc_auc_analysis(self, binary_predictions):
        """Test ROC-AUC analysis."""
        y_true, _, y_pred_proba = binary_predictions
        result = ClassificationEvaluator.roc_auc_analysis(y_true, y_pred_proba)

        assert "AUC" in result
        assert "FPR" in result
        assert "TPR" in result
        assert 0 <= result["AUC"] <= 1

    def test_enrichment_factor(self, binary_predictions):
        """Test enrichment factor calculation."""
        y_true, _, y_pred_proba = binary_predictions
        ef = ClassificationEvaluator.enrichment_factor(y_true, y_pred_proba, percentile=0.25)

        assert ef >= 0

    def test_bedroc(self, binary_predictions):
        """Test BEDROC calculation."""
        y_true, _, y_pred_proba = binary_predictions
        bedroc = ClassificationEvaluator.bedroc(y_true, y_pred_proba)

        assert -1 <= bedroc <= 1

    def test_confusion_matrix_metrics(self, binary_predictions):
        """Test confusion matrix metrics."""
        y_true, y_pred, _ = binary_predictions
        metrics = ClassificationEvaluator.confusion_matrix_metrics(y_true, y_pred)

        assert "Sensitivity" in metrics
        assert "Specificity" in metrics
        assert "Precision" in metrics
        assert "F1" in metrics

    def test_confusion_matrix_values(self, binary_predictions):
        """Test confusion matrix metric values."""
        y_true, y_pred, _ = binary_predictions
        metrics = ClassificationEvaluator.confusion_matrix_metrics(y_true, y_pred)

        # All metrics should be between 0 and 1
        assert 0 <= metrics["Sensitivity"] <= 1
        assert 0 <= metrics["Specificity"] <= 1
        assert 0 <= metrics["Precision"] <= 1


class TestCalibrationAnalyzer:
    """Test calibration analysis."""

    @pytest.fixture
    def well_calibrated_predictions(self):
        """Create well-calibrated predictions."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        return y_true, y_pred_proba

    @pytest.fixture
    def poorly_calibrated_predictions(self):
        """Create poorly-calibrated predictions."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred_proba = np.array([0.9, 0.9, 0.9, 0.1, 0.1, 0.1])
        return y_true, y_pred_proba

    def test_expected_calibration_error_well_calibrated(self, well_calibrated_predictions):
        """Test ECE for well-calibrated predictions."""
        y_true, y_pred_proba = well_calibrated_predictions
        ece = CalibrationAnalyzer.expected_calibration_error(y_true, y_pred_proba)

        assert ece >= 0

    def test_expected_calibration_error_poorly_calibrated(
        self, poorly_calibrated_predictions
    ):
        """Test ECE for poorly-calibrated predictions."""
        y_true, y_pred_proba = poorly_calibrated_predictions
        ece_poor = CalibrationAnalyzer.expected_calibration_error(y_true, y_pred_proba)

        # Poorly calibrated should have higher ECE
        y_true_good = np.array([0, 0, 0, 1, 1, 1])
        y_pred_proba_good = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
        ece_good = CalibrationAnalyzer.expected_calibration_error(y_true_good, y_pred_proba_good)

        assert ece_poor >= ece_good

    def test_max_calibration_error(self, well_calibrated_predictions):
        """Test MCE calculation."""
        y_true, y_pred_proba = well_calibrated_predictions
        mce = CalibrationAnalyzer.max_calibration_error(y_true, y_pred_proba)

        assert mce >= 0
