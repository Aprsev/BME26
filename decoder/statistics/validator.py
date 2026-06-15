"""Statistical validation with permutation tests, bootstrap CI, and FDR correction."""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr
from sklearn.utils import resample

from decoder.core.base import BaseStatistic
from decoder.core.interfaces import AssociationMatrix, BehaviorData, NeuralData

logger = logging.getLogger(__name__)


class PermutationValidator(BaseStatistic):
    """Validate neural-behavior associations using:

    1. Permutation testing (shuffle behavior labels, recompute correlations)
    2. Bootstrap confidence intervals
    3. FDR correction for multiple comparisons
    """

    def __init__(
        self,
        n_permutations: int = 1000,
        alpha: float = 0.05,
        fdr_method: str = "benjamini_hochberg",
        bootstrap_n: int = 500,
        bootstrap_ci: float = 0.95,
        random_state: int = 42,
    ):
        self.n_permutations = n_permutations
        self.alpha = alpha
        self.fdr_method = fdr_method
        self.bootstrap_n = bootstrap_n
        self.bootstrap_ci = bootstrap_ci
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

        self._results: dict = {}

    def validate(
        self,
        association: AssociationMatrix,
        neural_data: Optional[NeuralData] = None,
        behavior_data: Optional[BehaviorData] = None,
    ) -> AssociationMatrix:
        """Run full statistical validation pipeline."""
        logger.info(
            f"Statistical validation: {self.n_permutations} permutations, "
            f"FDR={self.fdr_method}, α={self.alpha}"
        )

        # Step 1: Permutation test (requires time series data)
        if neural_data is not None and behavior_data is not None:
            p_values = self._permutation_test_data_driven(
                neural_data, behavior_data, association
            )
        else:
            p_values = self._permutation_test(association)

        # Step 2: FDR correction
        significant = self._fdr_correction(p_values)

        # Step 3: Bootstrap CI (if we have data)
        ci_lower, ci_upper = None, None
        if neural_data is not None and behavior_data is not None:
            ci_lower, ci_upper = self._bootstrap_ci(
                neural_data, behavior_data, association
            )

        n_sig = np.sum(significant)
        logger.info(
            f"  Significant after FDR: {n_sig}/{significant.size} "
            f"({n_sig / significant.size * 100:.1f}%)"
        )

        association.p_values = p_values
        association.significant = significant

        self._results = {
            "p_values": p_values,
            "significant": significant,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "n_permutations": self.n_permutations,
            "fdr_method": self.fdr_method,
            "alpha": self.alpha,
        }

        return association

    def _permutation_test(self, association: AssociationMatrix) -> NDArray:
        """Legacy permutation test: shuffle matrix elements."""
        obs_matrix = association.matrix
        n_rows, n_cols = obs_matrix.shape

        null_distributions = np.zeros((self.n_permutations, n_rows, n_cols))
        for perm_idx in range(self.n_permutations):
            shuffled = obs_matrix.copy()
            for i in range(n_rows):
                shuffled[i] = self.rng.permutation(shuffled[i])
            null_distributions[perm_idx] = shuffled

        p_values = np.zeros((n_rows, n_cols))
        for i in range(n_rows):
            for j in range(n_cols):
                obs_val = abs(obs_matrix[i, j])
                null_vals = abs(null_distributions[:, i, j])
                p_values[i, j] = (np.sum(null_vals >= obs_val) + 1) / (
                    self.n_permutations + 1
                )
        return p_values

    def _permutation_test_data_driven(
        self,
        neural_data: NeuralData,
        behavior_data: BehaviorData,
        association: AssociationMatrix,
    ) -> NDArray:
        """Proper permutation test: shuffle behavior time series, recompute correlations.

        This is a more rigorous approach that preserves the temporal structure
        of neural data while destroying the neural-behavior coupling.
        """
        neural_activity = neural_data.activity  # (N_cells, T)
        behav_embeddings = behavior_data.embeddings  # (T, D)

        T = neural_activity.shape[1]
        n_rows, n_cols = association.matrix.shape

        # We need to compute correlations between neural dims and behav dims
        # Use the neural latent dimensions from the activity matrix directly
        # For simplicity, compute PCA on neural data and use first n_rows dims
        from sklearn.decomposition import PCA as _PCA

        pca_n = _PCA(n_components=n_rows)
        neural_latent = pca_n.fit_transform(neural_activity.T)

        pca_b = _PCA(n_components=n_cols)
        behav_latent = pca_b.fit_transform(behav_embeddings)

        # Observed correlations
        obs_corr = np.zeros((n_rows, n_cols))
        from scipy.stats import pearsonr as _pearsonr
        for i in range(n_rows):
            for j in range(n_cols):
                c, _ = _pearsonr(neural_latent[:, i], behav_latent[:, j])
                obs_corr[i, j] = c

        # Generate null by shuffling behavior timepoints
        null_distributions = np.zeros((self.n_permutations, n_rows, n_cols))
        for perm_idx in range(self.n_permutations):
            shuffled_indices = self.rng.permutation(T)
            behav_shuffled = behav_latent[shuffled_indices]

            for i in range(n_rows):
                for j in range(n_cols):
                    c, _ = _pearsonr(neural_latent[:, i], behav_shuffled[:, j])
                    null_distributions[perm_idx, i, j] = c

        # Two-sided p-value
        p_values = np.zeros((n_rows, n_cols))
        for i in range(n_rows):
            for j in range(n_cols):
                obs_val = abs(obs_corr[i, j])
                null_vals = abs(null_distributions[:, i, j])
                p_values[i, j] = (np.sum(null_vals >= obs_val) + 1) / (
                    self.n_permutations + 1
                )

        return p_values

    def _fdr_correction(self, p_values: NDArray) -> NDArray:
        """Apply FDR correction (Benjamini-Hochberg or Benjamini-Yekutieli)."""
        n_tests = p_values.size
        if n_tests == 0:
            return np.array([], dtype=bool)

        flat_p = p_values.flatten()
        sorted_indices = np.argsort(flat_p)
        sorted_p = flat_p[sorted_indices]

        if self.fdr_method == "benjamini_hochberg":
            # Benjamini-Hochberg
            thresholds = (np.arange(1, n_tests + 1) / n_tests) * self.alpha
        elif self.fdr_method == "benjamini_yekutieli":
            # Benjamini-Yekutieli (more conservative, for dependent tests)
            c_m = np.sum(1.0 / np.arange(1, n_tests + 1))
            thresholds = (np.arange(1, n_tests + 1) / (n_tests * c_m)) * self.alpha
        else:
            raise ValueError(f"Unknown FDR method: {self.fdr_method}")

        # Find max index where p_value <= threshold
        below = sorted_p <= thresholds
        if np.any(below):
            max_k = np.max(np.where(below)[0])
            threshold = sorted_p[max_k]
        else:
            threshold = 0.0

        significant = flat_p <= threshold
        return significant.reshape(p_values.shape)

    def _bootstrap_ci(
        self,
        neural_data: NeuralData,
        behavior_data: BehaviorData,
        association: AssociationMatrix,
    ) -> Tuple[NDArray, NDArray]:
        """Compute bootstrap confidence intervals for association strengths.

        Resamples time points with replacement and recomputes correlations
        between neural latent and behavior latent dimensions.
        """
        from sklearn.decomposition import PCA as _PCA
        from scipy.stats import pearsonr as _pearsonr

        T = neural_data.n_timepoints

        # Compute neural and behavior latent representations
        pca_n = _PCA(n_components=min(10, neural_data.n_cells))
        neural_latent = pca_n.fit_transform(neural_data.activity.T)

        pca_b = _PCA(n_components=min(10, behavior_data.embedding_dim))
        behav_latent = pca_b.fit_transform(behavior_data.embeddings)

        n_rows = min(neural_latent.shape[1], association.matrix.shape[0])
        n_cols = min(behav_latent.shape[1], association.matrix.shape[1])

        boot_samples = np.zeros((self.bootstrap_n, n_rows, n_cols))

        for b in range(self.bootstrap_n):
            # Resample time points with replacement
            indices = self.rng.choice(T, size=T, replace=True)

            for i in range(n_rows):
                for j in range(n_cols):
                    c, _ = _pearsonr(
                        neural_latent[indices, i],
                        behav_latent[indices, j],
                    )
                    boot_samples[b, i, j] = c

        # Compute percentiles
        alpha_level = (1 - self.bootstrap_ci) / 2
        ci_lower = np.percentile(boot_samples, alpha_level * 100, axis=0)
        ci_upper = np.percentile(boot_samples, (1 - alpha_level) * 100, axis=0)

        # Pad to match original association matrix dimensions
        if n_rows < association.matrix.shape[0] or n_cols < association.matrix.shape[1]:
            ci_lower_full = np.zeros(association.matrix.shape)
            ci_upper_full = np.zeros(association.matrix.shape)
            ci_lower_full[:n_rows, :n_cols] = ci_lower
            ci_upper_full[:n_rows, :n_cols] = ci_upper
            ci_lower, ci_upper = ci_lower_full, ci_upper_full

        logger.info(
            f"  Bootstrap CI ({self.bootstrap_ci*100:.0f}%): "
            f"mean width = {np.mean(ci_upper - ci_lower):.4f}"
        )

        return ci_lower, ci_upper

    def compute(self, *args, **kwargs) -> AssociationMatrix:
        return self.validate(*args, **kwargs)

    def summarize(self) -> dict:
        return self._results.copy()
