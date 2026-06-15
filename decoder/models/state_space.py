"""State space builders for neural and behavioral data."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from decoder.core.base import BaseModel

logger = logging.getLogger(__name__)


class PCAStateSpaceBuilder(BaseModel):
    """Build latent state space using PCA.

    For neural data: input (T, N_cells) -> output (T, n_components)
    For behavior data: input (T, D) -> output (T, n_components)
    """

    def __init__(
        self,
        n_components: int = 20,
        whiten: bool = True,
        standardize: bool = True,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.whiten = whiten
        self.standardize = standardize
        self.random_state = random_state
        self.pca: Optional[PCA] = None
        self.scaler: Optional[StandardScaler] = None
        self.explained_variance_ratio_: Optional[NDArray] = None
        self._fitted = False

    def fit(
        self, X: NDArray, y: Optional[NDArray] = None
    ) -> "PCAStateSpaceBuilder":
        """Fit PCA on data matrix X of shape (n_samples, n_features)."""
        logger.info(
            f"Fitting PCA (n={self.n_components}, whiten={self.whiten}) "
            f"on {X.shape}"
        )

        if self.standardize:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = X

        n_components = min(self.n_components, X_scaled.shape[1], X_scaled.shape[0])
        if n_components < self.n_components:
            logger.warning(
                f"Reducing n_components from {self.n_components} to {n_components}"
            )

        self.pca = PCA(
            n_components=n_components,
            whiten=self.whiten,
            random_state=self.random_state,
        )
        self.pca.fit(X_scaled)
        self.explained_variance_ratio_ = self.pca.explained_variance_ratio_
        self._fitted = True

        logger.info(
            f"  Explained variance: "
            f"{self.explained_variance_ratio_.sum():.3f} "
            f"(top-5: {self.explained_variance_ratio_[:5].round(3)})"
        )
        return self

    def transform(self, X: NDArray) -> NDArray:
        """Project data to latent space."""
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if self.standardize and self.scaler is not None:
            X_scaled = self.scaler.transform(X)
        else:
            X_scaled = X
        return self.pca.transform(X_scaled)  # type: ignore


class UMAPStateSpaceBuilder(BaseModel):
    """Build latent state space using UMAP (for visualization-quality embeddings)."""

    def __init__(
        self,
        n_components: int = 10,
        n_neighbors: int = 30,
        min_dist: float = 0.3,
        metric: str = "euclidean",
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.metric = metric
        self.random_state = random_state
        self.umap_model = None
        self._fitted = False

    def fit(
        self, X: NDArray, y: Optional[NDArray] = None
    ) -> "UMAPStateSpaceBuilder":
        """Fit UMAP on data."""
        try:
            import umap

            self.umap_model = umap.UMAP(
                n_components=self.n_components,
                n_neighbors=self.n_neighbors,
                min_dist=self.min_dist,
                metric=self.metric,
                random_state=self.random_state,
                verbose=False,
            )
            self.umap_model.fit(X)
            self._fitted = True
        except ImportError:
            logger.warning("umap-learn not installed, falling back to PCA")
            return PCAStateSpaceBuilder(
                n_components=self.n_components, random_state=self.random_state
            ).fit(X)
        return self

    def transform(self, X: NDArray) -> NDArray:
        if not self._fitted:
            raise RuntimeError("Model not fitted.")
        if self.umap_model is not None:
            return self.umap_model.transform(X)
        raise RuntimeError("UMAP model not available")
