"""Tests for utility functions."""

import numpy as np
import pytest

from decoder.utils.data import (
    align_timeseries,
    simulate_behavior_data,
    simulate_neural_data,
)
from decoder.utils.metrics import (
    compute_behavior_state_dwell_times,
    compute_ensemble_coactivity,
    compute_mutual_information,
    compute_state_transition_matrix,
)


class TestSimulateNeuralData:
    def test_simulation(self):
        data = simulate_neural_data(
            n_cells=30,
            n_timepoints=500,
            n_ensembles=3,
            random_state=42,
        )
        assert data.activity.shape == (30, 500)
        assert data.n_cells == 30
        assert data.sampling_rate == 30.0

    def test_reproducible(self):
        d1 = simulate_neural_data(random_state=42)
        d2 = simulate_neural_data(random_state=42)
        np.testing.assert_array_almost_equal(d1.activity, d2.activity)


class TestSimulateBehaviorData:
    def test_simulation(self):
        data = simulate_behavior_data(
            n_timepoints=500,
            n_states=4,
            embedding_dim=128,
            random_state=42,
        )
        assert data.states.shape == (500,)
        assert data.embeddings.shape == (500, 128)
        assert len(np.unique(data.states)) <= 4

    def test_coupled_simulation(self):
        neural = simulate_neural_data(
            n_cells=20, n_timepoints=500, n_ensembles=3, random_state=42
        )
        ensemble_act = neural.activity[:3].T  # Use first 3 cells as ensemble proxy
        data = simulate_behavior_data(
            n_timepoints=500,
            n_ensembles=3,
            ensemble_activity=ensemble_act,
            random_state=42,
        )
        assert data.embeddings.shape == (500, 384)


class TestAlignTimeseries:
    def test_same_rate(self):
        neural = simulate_neural_data(n_timepoints=500, random_state=42)
        behav = simulate_behavior_data(n_timepoints=500, random_state=42)
        n, b = align_timeseries(neural, behav)
        assert n.n_timepoints == b.n_timepoints

    def test_different_rates(self):
        neural = simulate_neural_data(n_timepoints=600, sampling_rate=30.0, random_state=42)
        behav = simulate_behavior_data(n_timepoints=300, sampling_rate=15.0, random_state=42)
        n, b = align_timeseries(neural, behav)
        assert n.n_timepoints == b.n_timepoints


class TestMetrics:
    def test_state_transition_matrix(self):
        states = np.array([0, 0, 1, 1, 0, 2, 2, 1])
        trans = compute_state_transition_matrix(states)
        assert trans.shape == (3, 3)
        assert np.allclose(trans.sum(axis=1), 1.0)

    def test_ensemble_coactivity(self):
        from decoder.core.interfaces import EnsembleActivity

        activity = np.random.randn(100, 4)
        ensemble = EnsembleActivity(
            activity=activity,
            ensemble_weights=np.random.randn(10, 4),
            ensemble_indices=[[0, 1], [2, 3], [4, 5], [6, 7]],
        )
        coact = compute_ensemble_coactivity(ensemble)
        assert coact.shape == (4, 4)

    def test_dwell_times(self):
        states = np.array([0, 0, 0, 1, 1, 0, 0, 2, 2, 2])
        dwell = compute_behavior_state_dwell_times(states)
        assert 0 in dwell
        assert 1 in dwell
        assert 2 in dwell

    def test_mutual_information(self):
        from decoder.core.interfaces import BehaviorState, NeuralState

        neural = NeuralState(latent=np.random.randn(200, 5))
        behav = BehaviorState(latent=np.random.randn(200, 3))
        mi = compute_mutual_information(neural, behav)
        assert 0 <= mi <= 5  # Reasonable range
