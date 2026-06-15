"""End-to-end tests for the full decoder pipeline."""

import logging

import numpy as np
import pytest

from decoder.core.factory import DecoderFactory
from decoder.core.pipeline import DecoderPipeline
from decoder.utils.data import simulate_behavior_data, simulate_neural_data

logging.basicConfig(level=logging.INFO)


class TestDecoderPipeline:
    @pytest.fixture
    def data(self):
        np.random.seed(42)
        neural = simulate_neural_data(
            n_cells=30,
            n_timepoints=1000,
            n_ensembles=4,
            random_state=42,
        )
        # Use neural ensemble activity to create coupled behavior
        ensemble_act = neural.activity[:4].T  # (1000, 4)
        behav = simulate_behavior_data(
            n_timepoints=1000,
            n_states=5,
            n_ensembles=4,
            ensemble_activity=ensemble_act,
            random_state=42,
        )
        return neural, behav

    def test_full_pipeline(self, data):
        neural, behav = data
        config = None  # Use default config
        factory = DecoderFactory(config)
        pipeline = factory.build_full_pipeline()
        result = pipeline.fit_transform(neural, behav)
        assert result is not None
        assert result.neural_state is not None
        assert result.behavior_state is not None
        assert result.ensemble_activity is not None
        assert result.static_association is not None
        assert result.atlas is not None

        # Check atlas structure
        atlas = result.atlas
        assert len(atlas.ensemble_labels) > 0
        assert len(atlas.behavior_labels) > 0
        assert atlas.association_matrix is not None
        assert atlas.p_values is not None
        assert atlas.significant_mask is not None

    def test_pipeline_config(self, data):
        """Test with custom configuration."""
        from decoder.core.interfaces import DecoderConfig

        neural, behav = data
        config = DecoderConfig(
            neural_dim=5,
            n_ensembles=3,
            alignment_n_components=3,
            window_size=200,
            step_size=50,
            n_permutations=50,
        )
        factory = DecoderFactory(config)
        pipeline = factory.build_full_pipeline()
        result = pipeline.fit_transform(neural, behav)
        assert result.neural_state.latent_dim == 5
        assert result.ensemble_activity.n_ensembles == 3

    def test_transform_new_data(self, data):
        neural, behav = data
        factory = DecoderFactory()
        pipeline = factory.build_full_pipeline()
        pipeline.fit(neural, behav)

        # Transform with different data
        neural2 = simulate_neural_data(
            n_cells=30, n_timepoints=500, n_ensembles=4, random_state=99
        )
        behav2 = simulate_behavior_data(
            n_timepoints=500, n_ensembles=4, random_state=99
        )
        result = pipeline.transform(neural2, behav2)
        assert result is not None
