"""Analytical metrics for assessing neural-behavior associations."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import pdist, squareform
from scipy.stats import entropy

from decoder.core.interfaces import (
    AssociationMatrix,
    BehaviorState,
    EnsembleActivity,
    NeuralState,
)


def compute_state_transition_matrix(states: NDArray[np.int64]) -> NDArray:
    """Compute behavior state transition probability matrix."""
    n_states = len(np.unique(states))
    trans_mat = np.zeros((n_states, n_states))

    for t in range(len(states) - 1):
        trans_mat[states[t], states[t + 1]] += 1

    # Normalize to probabilities
    row_sums = trans_mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    trans_mat = trans_mat / row_sums

    return trans_mat


def compute_ensemble_coactivity(
    ensemble_activity: EnsembleActivity, threshold: float = 0.5
) -> NDArray:
    """Compute co-activity matrix between ensembles (pairwise correlation)."""
    activity = ensemble_activity.activity  # (T, n_ensembles)
    return np.corrcoef(activity.T)


def compute_behavior_state_dwell_times(states: NDArray[np.int64]) -> Dict[int, NDArray]:
    """Compute dwell times for each behavior state."""
    dwell_times: Dict[int, List[int]] = {}
    current_state = states[0]
    current_duration = 1

    for t in range(1, len(states)):
        if states[t] == current_state:
            current_duration += 1
        else:
            if current_state not in dwell_times:
                dwell_times[current_state] = []
            dwell_times[current_state].append(current_duration)
            current_state = states[t]
            current_duration = 1

    # Last episode
    if current_state not in dwell_times:
        dwell_times[current_state] = []
    dwell_times[current_state].append(current_duration)

    return {k: np.array(v) for k, v in dwell_times.items()}


def compute_mutual_information(
    neural_state: NeuralState,
    behavior_state: BehaviorState,
    n_bins: int = 20,
) -> float:
    """Compute mutual information between neural and behavior latent states.

    MI quantifies how much knowing the neural state reduces uncertainty
    about the behavior state (and vice versa).
    """
    X = neural_state.latent
    Y = behavior_state.latent

    # Discretize both into bins
    mi_values = []
    for d in range(min(X.shape[1], Y.shape[1], 5)):
        x_binned = np.digitize(X[:, d], np.percentile(X[:, d], np.linspace(0, 100, n_bins)))
        y_binned = np.digitize(Y[:, d], np.percentile(Y[:, d], np.linspace(0, 100, n_bins)))

        # Compute MI = H(X) + H(Y) - H(X,Y)
        from sklearn.metrics import mutual_info_score
        mi = mutual_info_score(x_binned, y_binned)
        mi_values.append(mi)

    return np.mean(mi_values) if mi_values else 0.0
