"""
QSAR model training and inference.

Provides high-level training functions for regression and classification
models with scikit-learn and XGBoost.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Union, Any
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
import xgboost as xgb
import joblib
from pathlib import Path
import json


class QSARModel:
    """Wrapper for QSAR model with training and prediction."""

    def __init__(self, model_type: str = "xgboost", task: str = "regression"):
        """
        Initialize QSAR model.

        Args:
            model_type: Type of model ("xgboost", "random_forest", "linear").
            task: Type of task ("regression" or "classification").
        """
        self.model_type = model_type
        self.task = task
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.metadata = {}

    def _get_base_model(self):
        """Get untrained base model."""
        if self.model_type == "xgboost":
            if self.task == "regression":
                return xgb.XGBRegressor(
                    max_depth=5,
                    learning_rate=0.1,
                    n_estimators=100,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                )
            else:
                return xgb.XGBClassifier(
                    max_depth=5,
                    learning_rate=0.1,
                    n_estimators=100,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    eval_metric="logloss",
                )
        elif self.model_type == "random_forest":
            if self.task == "regression":
                return RandomForestRegressor(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1,
                )
            else:
                return RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42,
                    n_jobs=-1,
                )
        elif self.model_type == "linear":
            if self.task == "regression":
                return LinearRegression()
            else:
                return LogisticRegression(random_state=42, max_iter=1000)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list = None,
        **kwargs,
    ) -> None:
        """
        Train QSAR model.

        Args:
            X: Training features.
            y: Training targets.
            feature_names: Optional list of feature names.
            **kwargs: Additional arguments passed to model.fit().
        """
        self.feature_names = feature_names
        self.metadata = {
            "n_samples": len(X),
            "n_features": X.shape[1],
            "task": self.task,
            "model_type": self.model_type,
        }

        self.model = self._get_base_model()
        self.model.fit(X, y, **kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.

        Args:
            X: Feature matrix.

        Returns:
            Predicted values.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities (for classification).

        Args:
            X: Feature matrix.

        Returns:
            Predicted probabilities.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("This model does not support predict_proba")
        return self.model.predict_proba(X)

    def feature_importance(self) -> pd.DataFrame:
        """
        Get feature importances.

        Returns:
            DataFrame with feature names and importance scores.
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_).ravel()
        else:
            raise ValueError("Model does not have feature importances")

        feature_names = (
            self.feature_names
            if self.feature_names is not None
            else [f"Feature_{i}" for i in range(len(importances))]
        )

        df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": importances,
            }
        )

        return df.sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, path: Union[str, Path]) -> None:
        """
        Save model to disk.

        Args:
            path: Path to save model.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "model": self.model,
                "metadata": self.metadata,
                "feature_names": self.feature_names,
            },
            path,
        )

    def load(self, path: Union[str, Path]) -> None:
        """
        Load model from disk.

        Args:
            path: Path to load model from.
        """
        data = joblib.load(path)
        self.model = data["model"]
        self.metadata = data["metadata"]
        self.feature_names = data["feature_names"]


class ModelFactory:
    """Factory for creating and training QSAR models."""

    @staticmethod
    def train_regression(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray = None,
        y_test: np.ndarray = None,
        model_type: str = "xgboost",
        feature_names: list = None,
    ) -> QSARModel:
        """
        Train regression QSAR model.

        Args:
            X_train: Training features.
            y_train: Training targets.
            X_test: Optional test features for early stopping.
            y_test: Optional test targets for early stopping.
            model_type: Type of model to train.
            feature_names: Optional list of feature names.

        Returns:
            Trained QSARModel instance.
        """
        model = QSARModel(model_type=model_type, task="regression")

        # Prepare kwargs for model training
        kwargs = {}
        if X_test is not None and y_test is not None and model_type == "xgboost":
            kwargs["eval_set"] = [(X_test, y_test)]
            kwargs["verbose"] = False

        model.train(X_train, y_train, feature_names=feature_names, **kwargs)
        return model

    @staticmethod
    def train_classification(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray = None,
        y_test: np.ndarray = None,
        model_type: str = "xgboost",
        feature_names: list = None,
    ) -> QSARModel:
        """
        Train classification QSAR model.

        Args:
            X_train: Training features.
            y_train: Training targets.
            X_test: Optional test features for early stopping.
            y_test: Optional test targets for early stopping.
            model_type: Type of model to train.
            feature_names: Optional list of feature names.

        Returns:
            Trained QSARModel instance.
        """
        model = QSARModel(model_type=model_type, task="classification")

        # Prepare kwargs for model training
        kwargs = {}
        if X_test is not None and y_test is not None and model_type == "xgboost":
            kwargs["eval_set"] = [(X_test, y_test)]
            kwargs["verbose"] = False

        model.train(X_train, y_train, feature_names=feature_names, **kwargs)
        return model
