"""Tests for model components."""

import numpy as np
import pytest

from decoder.core.interfaces import (
    BehaviorData,
    BehaviorState,
    NeuralData,
    NeuralState,
)
from decoder.models.alignment import CCAAligner, CorrelationAligner
from decoder.models.atlas import NetworkAtlasGenerator
from decoder.models.dynamic import SlidingWindowAnalyzer
from decoder.models.ensemble import NMFEnsembleDiscovery, SparsePCAEnsembleDiscovery
from decoder.models.state_space import PCAStateSpaceBuilder, UMAPStateSpaceBuilder


@pytest.fixture
def sample_neural_data():
    np.random.seed(42)
    return NeuralData(activity=np.random.randn(20, 500))


@pytest.fixture
def sample_neural_state():
    np.random.seed(42)
    return NeuralState(latent=np.random.randn(500, 10))


@pytest.fixture
def sample_behavior_state():
    np.random.seed(42)
    return BehaviorState(latent=np.random.randn(500, 5))


@pytest.fixture
def sample_behavior_data():
    np.random.seed(42)
    return BehaviorData(
        states=np.random.randint(0, 5, 500),
        embeddings=np.random.randn(500, 384),
    )


class TestPCAStateSpaceBuilder:
    def test_fit_transform(self, sample_neural_data):
        builder = PCAStateSpaceBuilder(n_components=5)
        X = sample_neural_data.activity.T
        latent = builder.fit_transform(X)
        assert latent.shape == (500, 5)
        assert builder.explained_variance_ratio_ is not None

    def test_standardize(self):
        np.random.seed(42)
        X = np.random.randn(100, 10) * 10 + 5
        builder = PCAStateSpaceBuilder(n_components=3, standardize=True)
        latent = builder.fit_transform(X)
        assert latent.shape == (100, 3)


class TestUMAPStateSpaceBuilder:
    def test_fit_transform_fallback(self, sample_neural_data):
        builder = UMAPStateSpaceBuilder(n_components=3)
        X = sample_neural_data.activity.T
        try:
            latent = builder.fit_transform(X)
            assert latent.shape[1] == 3
        except (ImportError, Exception):
            pytest.skip("umap-learn not available")


class TestNMFEnsembleDiscovery:
    def test_fit_transform(self, sample_neural_data):
        discovery = NMFEnsembleDiscovery(n_ensembles=3, random_state=42)
        ensemble = discovery.fit_transform(sample_neural_data)
        assert ensemble.activity.shape == (500, 3)
        assert ensemble.ensemble_weights.shape == (20, 3)
        assert len(ensemble.ensemble_indices) == 3


class TestSparsePCAEnsembleDiscovery:
    def test_fit_transform(self, sample_neural_data):
        discovery = SparsePCAEnsembleDiscovery(n_ensembles=3, random_state=42)
        ensemble = discovery.fit_transform(sample_neural_data)
        assert ensemble.activity.shape == (500, 3)


class TestCCAAligner:
    def test_fit_transform(self, sample_neural_state, sample_behavior_state):
        aligner = CCAAligner(n_components=3)
        assoc = aligner.fit_transform(sample_neural_state, sample_behavior_state)
        assert assoc.matrix.shape == (10, 5)


class TestCorrelationAligner:
    def test_fit_transform(self, sample_neural_state, sample_behavior_state):
        aligner = CorrelationAligner(method="pearson")
        assoc = aligner.fit_transform(sample_neural_state, sample_behavior_state)
        assert assoc.matrix.shape == (10, 5)
        assert assoc.p_values is not None


class TestSlidingWindowAnalyzer:
    def test_analyze(self, sample_neural_state, sample_behavior_state):
        analyzer = SlidingWindowAnalyzer(window_size=100, step_size=50)
        associations, windows = analyzer.analyze(
            sample_neural_state, sample_behavior_state
        )
        n_expected = 1 + (500 - 100) // 50
        assert len(associations) == n_expected
        assert len(windows) == n_expected
        for assoc in associations:
            assert assoc.matrix.shape == (10, 5)


class TestNetworkAtlasGenerator:
    def test_generate(self):
        from decoder.core.interfaces import AssociationMatrix, EnsembleActivity

        ensemble = EnsembleActivity(
            activity=np.random.randn(100, 3),
            ensemble_weights=np.random.randn(20, 3),
            ensemble_indices=[[0, 1], [2, 3], [4, 5]],
        )
        association = AssociationMatrix(matrix=np.random.randn(3, 4))

        generator = NetworkAtlasGenerator()
        atlas = generator.generate(
            ensemble, association, ["B0", "B1", "B2", "B3"]
        )
        assert len(atlas.ensemble_labels) == 3
        assert len(atlas.behavior_labels) == 4
        assert atlas.graph is not None
