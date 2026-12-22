"""
Chemical space analysis and visualization.

Provides methods for dimensionality reduction, clustering, and
visualization of molecular chemical space.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Union, List
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings


class DimensionalityReduction:
    """Methods for reducing high-dimensional chemical space."""

    @staticmethod
    def pca(
        X: np.ndarray,
        n_components: int = 2,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, PCA]:
        """
        Apply PCA for dimensionality reduction.

        Args:
            X: Feature matrix.
            n_components: Number of components.
            random_state: Random seed.

        Returns:
            Tuple of (transformed data, fitted PCA model).
        """
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        pca = PCA(n_components=n_components, random_state=random_state)
        X_transformed = pca.fit_transform(X_scaled)

        return X_transformed, pca

    @staticmethod
    def tsne(
        X: np.ndarray,
        n_components: int = 2,
        perplexity: float = 30.0,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, TSNE]:
        """
        Apply t-SNE for dimensionality reduction.

        Args:
            X: Feature matrix.
            n_components: Number of components.
            perplexity: t-SNE perplexity parameter.
            random_state: Random seed.

        Returns:
            Tuple of (transformed data, fitted t-SNE model).
        """
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        tsne = TSNE(
            n_components=n_components,
            perplexity=min(perplexity, len(X) / 3),
            random_state=random_state,
            n_jobs=-1,
        )
        X_transformed = tsne.fit_transform(X_scaled)

        return X_transformed, tsne

    @staticmethod
    def umap(
        X: np.ndarray,
        n_components: int = 2,
        n_neighbors: int = 15,
        random_state: int = 42,
    ) -> Tuple[np.ndarray]:
        """
        Apply UMAP for dimensionality reduction.

        Args:
            X: Feature matrix.
            n_components: Number of components.
            n_neighbors: UMAP n_neighbors parameter.
            random_state: Random seed.

        Returns:
            Transformed data array.
        """
        try:
            import umap
        except ModuleNotFoundError as exc:
            if exc.name != "umap":
                raise
            warnings.warn("UMAP not installed. Install with: pip install umap-learn")
            return DimensionalityReduction.tsne(X, n_components, random_state=random_state)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            random_state=random_state,
        )
        X_transformed = reducer.fit_transform(X_scaled)
        return X_transformed, reducer


class ChemicalSpaceAnalyzer:
    """Analyze chemical space properties."""

    @staticmethod
    def clustering(
        X: np.ndarray,
        n_clusters: int = 5,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, KMeans]:
        """
        Cluster chemical space using k-means.

        Args:
            X: Feature matrix.
            n_clusters: Number of clusters.
            random_state: Random seed.

        Returns:
            Tuple of (cluster labels, fitted KMeans model).
        """
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        return labels, kmeans

    @staticmethod
    def diversity_analysis(
        X: np.ndarray,
        descriptors: pd.DataFrame = None,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Analyze diversity of chemical space.

        Args:
            X: Feature matrix or fingerprint array.
            descriptors: Optional DataFrame of descriptor values.

        Returns:
            Dictionary with diversity metrics.
        """
        from scipy.spatial.distance import pdist, squareform

        # Calculate pairwise distances
        distances = pdist(X, metric="euclidean")
        dist_matrix = squareform(distances)

        # Diversity metrics
        metrics = {
            "mean_distance": np.mean(distances),
            "std_distance": np.std(distances),
            "min_distance": np.min(distances),
            "max_distance": np.max(distances),
            "median_distance": np.median(distances),
            "n_molecules": len(X),
        }

        if descriptors is not None:
            # Descriptor-based diversity
            for col in descriptors.columns:
                if descriptors[col].dtype in [np.float64, np.int64]:
                    metrics[f"range_{col}"] = descriptors[col].max() - descriptors[col].min()
                    metrics[f"std_{col}"] = descriptors[col].std()

        return metrics

    @staticmethod
    def coverage_analysis(
        X_train: np.ndarray,
        X_test: np.ndarray,
        n_bins: int = 5,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Analyze whether test set covers training space.

        Args:
            X_train: Training feature matrix.
            X_test: Test feature matrix.
            n_bins: Number of bins for analysis.

        Returns:
            Dictionary with coverage metrics.
        """
        from scipy.spatial.distance import cdist

        # Find nearest neighbor distance from test to train
        distances = np.min(cdist(X_test, X_train, metric="euclidean"), axis=1)

        metrics = {
            "mean_nn_distance": np.mean(distances),
            "max_nn_distance": np.max(distances),
            "median_nn_distance": np.median(distances),
            "train_space_coverage": np.sum(distances < np.percentile(distances, 90))
            / len(X_test),
        }

        return metrics

    @staticmethod
    def outlier_detection(
        X: np.ndarray,
        threshold: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect outliers using isolation forest or distance-based method.

        Args:
            X: Feature matrix.
            threshold: Standard deviation threshold for outlier detection.

        Returns:
            Tuple of (outlier labels, outlier scores).
        """
        from sklearn.ensemble import IsolationForest

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Use Isolation Forest
        iso_forest = IsolationForest(contamination=0.1, random_state=42)
        outlier_labels = iso_forest.fit_predict(X_scaled)
        outlier_scores = iso_forest.score_samples(X_scaled)

        return outlier_labels, outlier_scores


class FeatureSpace:
    """Analyze feature/descriptor space."""

    @staticmethod
    def feature_correlation(
        X: np.ndarray,
        threshold: float = 0.8,
    ) -> pd.DataFrame:
        """
        Identify highly correlated features.

        Args:
            X: Feature matrix.
            threshold: Correlation threshold.

        Returns:
            DataFrame of correlated feature pairs.
        """
        corr_matrix = np.corrcoef(X.T)

        correlated_pairs = []
        for i in range(len(corr_matrix)):
            for j in range(i + 1, len(corr_matrix)):
                if abs(corr_matrix[i, j]) > threshold:
                    correlated_pairs.append(
                        {
                            "feature_1": i,
                            "feature_2": j,
                            "correlation": corr_matrix[i, j],
                        }
                    )

        return pd.DataFrame(correlated_pairs)

    @staticmethod
    def feature_variance(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate variance explained by each feature.

        Args:
            X: Feature matrix.

        Returns:
            Tuple of (variances, sorted indices).
        """
        variances = np.var(X, axis=0)
        sorted_indices = np.argsort(variances)[::-1]

        return variances, sorted_indices

    @staticmethod
    def remove_low_variance_features(
        X: np.ndarray,
        threshold: float = 0.01,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove features with low variance.

        Args:
            X: Feature matrix.
            threshold: Variance threshold.

        Returns:
            Tuple of (filtered matrix, kept indices).
        """
        variances = np.var(X, axis=0)
        kept_indices = np.where(variances > threshold)[0]

        return X[:, kept_indices], kept_indices
