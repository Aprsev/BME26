"""Tests for core interfaces and data structures."""

import numpy as np
import pytest

from decoder.core.interfaces import (
    AssociationMatrix,
    BehaviorData,
    DecoderConfig,
    EnsembleActivity,
    NeuralBehaviorAtlas,
    NeuralData,
    NeuralState,
)


class TestNeuralData:
    def test_basic_creation(self):
        data = NeuralData(activity=np.random.randn(10, 100))
        assert data.n_cells == 10
        assert data.n_timepoints == 100
        assert len(data.cell_ids) == 10
        assert len(data.cell_types) == 10

    def test_cell_types_default(self):
        data = NeuralData(activity=np.random.randn(5, 50))
        assert all(data.cell_types == "neuron")


class TestBehaviorData:
    def test_basic_creation(self):
        data = BehaviorData(
            states=np.zeros(100, dtype=np.int64),
            embeddings=np.random.randn(100, 384),
        )
        assert data.n_timepoints == 100
        assert data.n_states == 1
        assert data.embedding_dim == 384

    def test_state_labels_default(self):
        data = BehaviorData(
            states=np.array([0, 0, 1, 1, 2, 2]),
            embeddings=np.random.randn(6, 384),
        )
        assert 0 in data.state_labels
        assert 1 in data.state_labels
        assert 2 in data.state_labels


class TestDecoderConfig:
    def test_default_values(self):
        config = DecoderConfig()
        assert config.neural_dim == 20
        assert config.n_permutations == 1000
        assert config.random_state == 42

    def test_custom_values(self):
        config = DecoderConfig(neural_dim=10, n_permutations=500, window_size=200)
        assert config.neural_dim == 10
        assert config.n_permutations == 500
        assert config.window_size == 200


class TestEnsembleActivity:
    def test_creation(self):
        activity = np.random.randn(100, 5)
        weights = np.random.randn(50, 5)
        ea = EnsembleActivity(
            activity=activity,
            ensemble_weights=weights,
            ensemble_indices=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
        )
        assert ea.n_ensembles == 5
        assert ea.activity.shape == (100, 5)


class TestAssociationMatrix:
    def test_creation(self):
        mat = np.random.randn(5, 10)
        assoc = AssociationMatrix(matrix=mat)
        assert assoc.n_neural == 5
        assert assoc.n_behavior == 10

    def test_with_significance(self):
        mat = np.random.randn(5, 10)
        sig = np.random.rand(5, 10) < 0.05
        assoc = AssociationMatrix(matrix=mat, significant=sig)
        assert assoc.significant is not None


class TestNeuralBehaviorAtlas:
    def test_creation(self):
        atlas = NeuralBehaviorAtlas(
            ensemble_labels=["E1", "E2"],
            behavior_labels=["B1", "B2", "B3"],
            association_matrix=np.random.randn(2, 3),
            p_values=np.random.rand(2, 3),
            significant_mask=np.zeros((2, 3), dtype=bool),
            effect_sizes=np.abs(np.random.randn(2, 3)),
        )
        assert len(atlas.ensemble_labels) == 2
        assert len(atlas.behavior_labels) == 3
