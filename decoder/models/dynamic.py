"""Time-varying neural-behavior association analysis via sliding windows."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr

from decoder.core.base import BaseModel
from decoder.core.interfaces import AssociationMatrix, BehaviorState, NeuralState

logger = logging.getLogger(__name__)


class SlidingWindowAnalyzer(BaseModel):
    """Analyze time-varying neural-behavior associations using sliding windows.

    Computes dynamic correlation matrices over time, revealing how neural-behavior
    relationships evolve during an experiment.
    """

    def __init__(
        self,
        window_size: int = 100,
        step_size: int = 20,
        correlation_method: str = "pearson",
    ):
        self.window_size = window_size
        self.step_size = step_size
        self.correlation_method = correlation_method
        self._fitted = True  # no fitting needed

    def analyze(
        self,
        neural_state: NeuralState,
        behavior_state: BehaviorState,
    ) -> Tuple[List[AssociationMatrix], List[Tuple[int, int]]]:
        """Compute association matrices for each sliding window.

        Returns:
            associations: list of AssociationMatrix, one per window
            windows: list of (start, end) time indices
        """
        X = neural_state.latent  # (T, K_neural)
        Y = behavior_state.latent  # (T, K_behavior)

        T = X.shape[0]
        n_neural = X.shape[1]
        n_behav = Y.shape[1]

        windows: List[Tuple[int, int]] = []
        associations: List[AssociationMatrix] = []

        for start in range(0, T - self.window_size + 1, self.step_size):
            end = start + self.window_size
            windows.append((start, end))

            X_win = X[start:end]
            Y_win = Y[start:end]

            corr_matrix = np.zeros((n_neural, n_behav))
            for i in range(n_neural):
                for j in range(n_behav):
                    if np.std(X_win[:, i]) > 1e-10 and np.std(Y_win[:, j]) > 1e-10:
                        corr, _ = pearsonr(X_win[:, i], Y_win[:, j])
                        corr_matrix[i, j] = corr
                    else:
                        corr_matrix[i, j] = 0.0

            assoc = AssociationMatrix(
                matrix=corr_matrix,
                method=f"sliding_window_{self.correlation_method}",
            )
            associations.append(assoc)

        logger.info(
            f"Sliding window analysis: {len(associations)} windows "
            f"(window={self.window_size}, step={self.step_size})"
        )

        return associations, windows

    def fit(self, *args, **kwargs) -> "SlidingWindowAnalyzer":
        return self

    def transform(self, *args, **kwargs) -> Any:
        raise NotImplementedError("Use analyze() instead of transform()")
