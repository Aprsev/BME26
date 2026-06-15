"""Cross-modal alignment between neural and behavior latent spaces."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr
from sklearn.cross_decomposition import CCA

from decoder.core.base import BaseModel
from decoder.core.interfaces import AssociationMatrix, BehaviorState, NeuralState

logger = logging.getLogger(__name__)


class CCAAligner(BaseModel):
    """Canonical Correlation Analysis for cross-modal alignment.

    Finds linear projections of neural and behavior spaces that maximize
    correlation between them, producing an association matrix.
    """

    def __init__(self, n_components: int = 5):
        self.n_components = n_components
        self.cca: Optional[CCA] = None
        self._fitted = False

    def fit(
        self,
        neural_state: NeuralState,
        behavior_state: BehaviorState,
        y: Optional[NDArray] = None,
    ) -> "CCAAligner":
        """Fit CCA between neural and behavior latent spaces."""
        X = neural_state.latent  # (T, K_neural)
        Y = behavior_state.latent  # (T, K_behavior)

        n_components = min(self.n_components, X.shape[1], Y.shape[1])
        if n_components < self.n_components:
            logger.warning(
                f"Reducing CCA components from {self.n_components} to {n_components}"
            )

        logger.info(
            f"Fitting CCA (n={n_components}) between neural {X.shape} "
            f"and behavior {Y.shape}"
        )

        self.cca = CCA(n_components=n_components, max_iter=1000, tol=1e-6)
        self.cca.fit(X, Y)
        self._fitted = True

        # Compute canonical correlations
        X_c, Y_c = self.cca.transform(X, Y)
        correlations = []
        for i in range(n_components):
            corr, _ = pearsonr(X_c[:, i], Y_c[:, i])
            correlations.append(corr)

        logger.info(f"  Canonical correlations: {np.round(correlations, 3)}")
        logger.info(f"  Mean correlation: {np.mean(correlations):.4f}")

        return self

    def transform(
        self, neural_state: NeuralState, behavior_state: BehaviorState
    ) -> AssociationMatrix:
        """Compute full association matrix from fitted CCA."""
        if not self._fitted or self.cca is None:
            raise RuntimeError("CCA not fitted. Call fit() first.")

        X = neural_state.latent
        Y = behavior_state.latent

        # Project to canonical space
        X_c, Y_c = self.cca.transform(X, Y)

        # Build correlation matrix between all neural and behavior dims in canonical space
        n_neural_dim = X_c.shape[1]
        n_behav_dim = Y_c.shape[1]
        corr_matrix = np.zeros((n_neural_dim, n_behav_dim))

        for i in range(n_neural_dim):
            for j in range(n_behav_dim):
                corr, _ = pearsonr(X_c[:, i], Y_c[:, j])
                corr_matrix[i, j] = corr

        # Also compute a simpler association: correlation between each neural
        # latent dimension and each behavior latent dimension directly
        raw_corr_matrix = np.zeros((X.shape[1], Y.shape[1]))
        for i in range(X.shape[1]):
            for j in range(Y.shape[1]):
                corr, p = pearsonr(X[:, i], Y[:, j])
                raw_corr_matrix[i, j] = corr

        # Combine both: use CCA-transformed correlations for the association
        # matrix (aligned), and raw correlations as additional info

        return AssociationMatrix(
            matrix=raw_corr_matrix,
            method="cca",
            neural_labels=[f"neural_dim_{i}" for i in range(raw_corr_matrix.shape[0])],
            behavior_labels=[f"behav_dim_{i}" for i in range(raw_corr_matrix.shape[1])],
        )

    def fit_transform(
        self, neural_state: NeuralState, behavior_state: BehaviorState
    ) -> AssociationMatrix:
        """Fit and transform in one step."""
        self.fit(neural_state, behavior_state)
        return self.transform(neural_state, behavior_state)


class CorrelationAligner(BaseModel):
    """Simple Pearson/Spearman correlation-based cross-modal alignment.

    Computes correlation between each neural latent dimension and each
    behavior latent dimension.
    """

    def __init__(self, method: str = "pearson"):
        self.method = method
        self._corr_matrix: Optional[NDArray] = None
        self._pval_matrix: Optional[NDArray] = None

    def fit(
        self,
        neural_state: NeuralState,
        behavior_state: BehaviorState,
        y: Optional[NDArray] = None,
    ) -> "CorrelationAligner":
        """Compute correlation matrix."""
        X = neural_state.latent
        Y = behavior_state.latent

        if self.method == "pearson":
            from scipy.stats import pearsonr as corr_func
        elif self.method == "spearman":
            from scipy.stats import spearmanr as corr_func
        else:
            raise ValueError(f"Unknown method: {self.method}")

        n_neural = X.shape[1]
        n_behav = Y.shape[1]
        self._corr_matrix = np.zeros((n_neural, n_behav))
        self._pval_matrix = np.zeros((n_neural, n_behav))

        for i in range(n_neural):
            for j in range(n_behav):
                c, p = corr_func(X[:, i], Y[:, j])
                self._corr_matrix[i, j] = c
                self._pval_matrix[i, j] = p

        logger.info(
            f"Correlation alignment ({self.method}): "
            f"mean abs r = {np.abs(self._corr_matrix).mean():.4f}"
        )
        return self

    def transform(
        self, neural_state: NeuralState, behavior_state: BehaviorState
    ) -> AssociationMatrix:
        if self._corr_matrix is None:
            raise RuntimeError("Not fitted.")
        return AssociationMatrix(
            matrix=self._corr_matrix,
            p_values=self._pval_matrix,
            method=self.method,
        )

    def fit_transform(
        self, neural_state: NeuralState, behavior_state: BehaviorState
    ) -> AssociationMatrix:
        """Fit and transform in one step."""
        self.fit(neural_state, behavior_state)
        return self.transform(neural_state, behavior_state)
