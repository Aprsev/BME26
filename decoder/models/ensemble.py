"""Neural ensemble discovery using NMF and Sparse PCA."""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import NMF, SparsePCA

from decoder.core.base import BaseModel
from decoder.core.interfaces import EnsembleActivity, NeuralData

logger = logging.getLogger(__name__)


class NMFEnsembleDiscovery(BaseModel):
    """Discover neural ensembles via Non-negative Matrix Factorization.

    Decomposes neural activity (N_cells × T) into:
        W (N_cells × n_ensembles): cell weights per ensemble
        H (n_ensembles × T): ensemble temporal activity

    Returns EnsembleActivity with shape (T, n_ensembles).
    """

    def __init__(
        self,
        n_ensembles: int = 10,
        alpha: float = 0.01,
        l1_ratio: float = 0.0,
        max_iter: int = 2000,
        random_state: int = 42,
    ):
        self.n_ensembles = n_ensembles
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.random_state = random_state
        self.nmf: Optional[NMF] = None
        self._fitted = False

    def fit(
        self, neural_data: NeuralData, y: Optional[NDArray] = None
    ) -> "NMFEnsembleDiscovery":
        """Fit NMF on neural activity matrix."""
        X = neural_data.activity  # (N_cells, T)
        logger.info(f"Fitting NMF (n_ensembles={self.n_ensembles}, alpha={self.alpha}) "
                     f"on {X.shape}")

        # Ensure non-negative
        X_pos = X.copy()
        if X_pos.min() < 0:
            logger.warning("Data has negative values; shifting to non-negative for NMF")
            X_pos = X_pos - X_pos.min()

        self.nmf = NMF(
            n_components=self.n_ensembles,
            alpha_W=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=self.max_iter,
            random_state=self.random_state,
            init="nndsvd",
            solver="cd",
        )

        # NMF expects (n_samples, n_features) = (T, N_cells) for fit
        # sklearn NMF: fit(X) where X is (n_samples, n_features)
        #   W (n_components, n_features) => (n_ensembles, N_cells) weights
        #   H (n_samples, n_components) => (T, n_ensembles) temporal activity
        # Our data: activity (N_cells, T) -> .T -> (T, N_cells)

        self.nmf.fit(X_pos.T)  # (T, N_cells) -> learns (n_ensembles, N_cells) components
        self._fitted = True

        # Check reconstruction
        H = self.nmf.transform(X_pos.T)  # (T, n_ensembles)
        W = self.nmf.components_  # (n_ensembles, N_cells)
        reconstruction = H @ W
        error = np.mean((X_pos.T - reconstruction) ** 2)
        logger.info(f"  Reconstruction error: {error:.6f}")

        return self

    def transform(self, neural_data: NeuralData) -> EnsembleActivity:
        """Transform neural data to ensemble activity."""
        if not self._fitted or self.nmf is None:
            raise RuntimeError("Model not fitted.")
        X = neural_data.activity
        X_pos = X.copy()
        if X_pos.min() < 0:
            X_pos = X_pos - X_pos.min()

        H = self.nmf.transform(X_pos.T)  # (T, n_ensembles)
        W = self.nmf.components_  # (n_ensembles, N_cells)

        # Get cell indices per ensemble (top contributing cells)
        ensemble_indices: List[List[int]] = []
        for i in range(W.shape[0]):
            top_cells = np.argsort(W[i])[::-1][:10]  # top 10 cells
            ensemble_indices.append(top_cells.tolist())

        return EnsembleActivity(
            activity=H,
            ensemble_weights=W.T,  # (N_cells, n_ensembles)
            ensemble_indices=ensemble_indices,
            method="nmf",
            n_ensembles=self.n_ensembles,
        )


class SparsePCAEnsembleDiscovery(BaseModel):
    """Discover neural ensembles via Sparse PCA.

    Yields interpretable ensembles where each cell loads sparsely onto ensembles.
    """

    def __init__(
        self,
        n_ensembles: int = 10,
        alpha: float = 1.0,
        ridge_alpha: float = 0.01,
        max_iter: int = 1000,
        random_state: int = 42,
    ):
        self.n_ensembles = n_ensembles
        self.alpha = alpha
        self.ridge_alpha = ridge_alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.spca: Optional[SparsePCA] = None
        self._fitted = False

    def fit(
        self, neural_data: NeuralData, y: Optional[NDArray] = None
    ) -> "SparsePCAEnsembleDiscovery":
        """Fit Sparse PCA on neural data."""
        X = neural_data.activity.T  # (T, N_cells)
        logger.info(f"Fitting SparsePCA (n_ensembles={self.n_ensembles}, alpha={self.alpha}) "
                     f"on {X.shape}")

        self.spca = SparsePCA(
            n_components=self.n_ensembles,
            alpha=self.alpha,
            ridge_alpha=self.ridge_alpha,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        self.spca.fit(X)
        self._fitted = True
        logger.info(f"  Non-zero coefficients per component: "
                     f"{[np.sum(np.abs(c) > 1e-6) for c in self.spca.components_]}")
        return self

    def transform(self, neural_data: NeuralData) -> EnsembleActivity:
        """Transform to ensemble activity."""
        if not self._fitted or self.spca is None:
            raise RuntimeError("Model not fitted.")
        X = neural_data.activity.T  # (T, N_cells)
        H = self.spca.transform(X)  # (T, n_ensembles)
        W = self.spca.components_  # (n_ensembles, N_cells)

        ensemble_indices: List[List[int]] = []
        for i in range(W.shape[0]):
            top_cells = np.argsort(np.abs(W[i]))[::-1][:10]
            ensemble_indices.append(top_cells.tolist())

        return EnsembleActivity(
            activity=H,
            ensemble_weights=W.T,  # (N_cells, n_ensembles)
            ensemble_indices=ensemble_indices,
            method="sparse_pca",
            n_ensembles=self.n_ensembles,
        )
