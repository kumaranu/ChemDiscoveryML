"""
Tests for QSAR model training.
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
from qsar_models.train import QSARModel, ModelFactory


class TestQSARModel:
    """Test QSAR model functionality."""

    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X_train = np.random.randn(50, 10)
        y_train = np.random.randn(50)
        X_test = np.random.randn(20, 10)
        y_test = np.random.randn(20)
        return X_train, y_train, X_test, y_test

    @pytest.fixture
    def classification_data(self):
        """Create sample classification data."""
        np.random.seed(42)
        X_train = np.random.randn(50, 10)
        y_train = np.random.randint(0, 2, 50)
        X_test = np.random.randn(20, 10)
        y_test = np.random.randint(0, 2, 20)
        return X_train, y_train, X_test, y_test

    def test_qsar_model_regression_creation(self):
        """Test QSAR model creation for regression."""
        model = QSARModel(model_type="xgboost", task="regression")

        assert model.model_type == "xgboost"
        assert model.task == "regression"
        assert model.model is None

    def test_qsar_model_classification_creation(self):
        """Test QSAR model creation for classification."""
        model = QSARModel(model_type="xgboost", task="classification")

        assert model.model_type == "xgboost"
        assert model.task == "classification"
        assert model.model is None

    def test_train_regression_model(self, sample_data):
        """Test training a regression model."""
        X_train, y_train, _, _ = sample_data
        model = QSARModel(model_type="xgboost", task="regression")

        model.train(X_train, y_train)

        assert model.model is not None
        assert model.metadata["n_samples"] == 50
        assert model.metadata["n_features"] == 10

    def test_predict_regression(self, sample_data):
        """Test making predictions with regression model."""
        X_train, y_train, X_test, _ = sample_data
        model = QSARModel(model_type="xgboost", task="regression")
        model.train(X_train, y_train)

        predictions = model.predict(X_test)

        assert len(predictions) == len(X_test)
        assert isinstance(predictions, np.ndarray)

    def test_train_classification_model(self, classification_data):
        """Test training a classification model."""
        X_train, y_train, _, _ = classification_data
        model = QSARModel(model_type="xgboost", task="classification")

        model.train(X_train, y_train)

        assert model.model is not None

    def test_predict_proba_classification(self, classification_data):
        """Test prediction probabilities for classification."""
        X_train, y_train, X_test, _ = classification_data
        model = QSARModel(model_type="xgboost", task="classification")
        model.train(X_train, y_train)

        proba = model.predict_proba(X_test)

        assert proba.shape[0] == len(X_test)
        assert proba.shape[1] == 2

    def test_feature_importance(self, sample_data):
        """Test feature importance extraction."""
        X_train, y_train, _, _ = sample_data
        feature_names = [f"feature_{i}" for i in range(10)]
        model = QSARModel(model_type="xgboost", task="regression")

        model.train(X_train, y_train, feature_names=feature_names)
        importance_df = model.feature_importance()

        assert len(importance_df) == 10
        assert "feature" in importance_df.columns
        assert "importance" in importance_df.columns

    def test_save_load_model(self, sample_data):
        """Test model saving and loading."""
        X_train, y_train, X_test, _ = sample_data
        model = QSARModel(model_type="xgboost", task="regression")
        model.train(X_train, y_train)

        # Get prediction from original model
        pred_original = model.predict(X_test)

        # Save and load
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "test_model.pkl"
            model.save(model_path)

            # Load model
            loaded_model = QSARModel()
            loaded_model.load(model_path)

            # Compare predictions
            pred_loaded = loaded_model.predict(X_test)
            np.testing.assert_array_almost_equal(pred_original, pred_loaded)

    def test_different_model_types(self, sample_data):
        """Test different model types."""
        X_train, y_train, X_test, _ = sample_data

        for model_type in ["xgboost", "random_forest", "linear"]:
            model = QSARModel(model_type=model_type, task="regression")
            model.train(X_train, y_train)
            predictions = model.predict(X_test)

            assert len(predictions) == len(X_test)


class TestModelFactory:
    """Test model factory functions."""

    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        np.random.seed(42)
        X_train = np.random.randn(50, 10)
        y_train = np.random.randn(50)
        X_test = np.random.randn(20, 10)
        y_test = np.random.randn(20)
        return X_train, y_train, X_test, y_test

    @pytest.fixture
    def classification_data(self):
        """Create sample classification data."""
        np.random.seed(42)
        X_train = np.random.randn(50, 10)
        y_train = np.random.randint(0, 2, 50)
        X_test = np.random.randn(20, 10)
        y_test = np.random.randint(0, 2, 20)
        return X_train, y_train, X_test, y_test

    def test_train_regression(self, sample_data):
        """Test regression model training via factory."""
        X_train, y_train, X_test, _ = sample_data

        model = ModelFactory.train_regression(
            X_train, y_train, model_type="xgboost"
        )

        assert model.task == "regression"
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_train_regression_with_test_set(self, sample_data):
        """Test regression model training with test set."""
        X_train, y_train, X_test, y_test = sample_data

        model = ModelFactory.train_regression(
            X_train, y_train, X_test=X_test, y_test=y_test, model_type="xgboost"
        )

        assert model.model is not None

    def test_train_classification(self, classification_data):
        """Test classification model training via factory."""
        X_train, y_train, X_test, _ = classification_data

        model = ModelFactory.train_classification(
            X_train, y_train, model_type="xgboost"
        )

        assert model.task == "classification"
        predictions = model.predict(X_test)
        assert len(predictions) == len(X_test)
