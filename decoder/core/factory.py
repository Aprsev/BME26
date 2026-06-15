"""Factory for creating decoder pipeline components."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from decoder.core.interfaces import DecoderConfig

logger = logging.getLogger(__name__)


class DecoderFactory:
    """Factory that wires together the full decoder pipeline."""

    def __init__(self, config: Optional[DecoderConfig] = None):
        self.config = config or DecoderConfig()
        self._components: Dict[str, Any] = {}

    def build_state_space_builder(self, modality: str = "neural"):
        """Build a state space builder (PCA by default)."""
        from decoder.models.state_space import PCAStateSpaceBuilder

        if modality == "neural":
            return PCAStateSpaceBuilder(
                n_components=self.config.neural_dim,
                whiten=self.config.neural_whiten,
                random_state=self.config.random_state,
            )
        elif modality == "behavior":
            return PCAStateSpaceBuilder(
                n_components=self.config.behavior_dim,
                whiten=False,
                random_state=self.config.random_state,
            )
        else:
            raise ValueError(f"Unknown modality: {modality}")

    def build_ensemble_discovery(self):
        """Build ensemble discovery model."""
        if self.config.ensemble_method == "nmf":
            from decoder.models.ensemble import NMFEnsembleDiscovery

            return NMFEnsembleDiscovery(
                n_ensembles=self.config.n_ensembles,
                alpha=self.config.ensemble_alpha,
                random_state=self.config.random_state,
            )
        elif self.config.ensemble_method == "sparse_pca":
            from decoder.models.ensemble import SparsePCAEnsembleDiscovery

            return SparsePCAEnsembleDiscovery(
                n_ensembles=self.config.n_ensembles,
                alpha=self.config.ensemble_alpha,
                random_state=self.config.random_state,
            )
        else:
            raise ValueError(f"Unknown ensemble method: {self.config.ensemble_method}")

    def build_cross_modal_aligner(self):
        """Build cross-modal aligner."""
        from decoder.models.alignment import CCAAligner

        return CCAAligner(n_components=self.config.alignment_n_components)

    def build_dynamic_analyzer(self):
        """Build dynamic association analyzer."""
        from decoder.models.dynamic import SlidingWindowAnalyzer

        return SlidingWindowAnalyzer(
            window_size=self.config.window_size,
            step_size=self.config.step_size,
            correlation_method=self.config.correlation_method,
        )

    def build_statistical_validator(self):
        """Build statistical validator."""
        from decoder.statistics.validator import PermutationValidator

        return PermutationValidator(
            n_permutations=self.config.n_permutations,
            alpha=self.config.alpha,
            fdr_method=self.config.fdr_method,
            bootstrap_n=self.config.bootstrap_n,
            bootstrap_ci=self.config.bootstrap_ci,
            random_state=self.config.random_state,
        )

    def build_atlas_generator(self):
        """Build atlas generator."""
        from decoder.models.atlas import NetworkAtlasGenerator

        return NetworkAtlasGenerator()

    def build_visualizer(self):
        """Build visualizer."""
        from decoder.visualization.plotter import DecoderVisualizer

        return DecoderVisualizer()

    def build_full_pipeline(self) -> "DecoderPipeline":
        """Build the complete decoder pipeline."""
        from decoder.core.pipeline import DecoderPipeline

        pipeline = DecoderPipeline(
            state_space_builder=self.build_state_space_builder("neural"),
            behavior_space_builder=self.build_state_space_builder("behavior"),
            ensemble_discovery=self.build_ensemble_discovery(),
            cross_modal_aligner=self.build_cross_modal_aligner(),
            dynamic_analyzer=self.build_dynamic_analyzer(),
            statistical_validator=self.build_statistical_validator(),
            atlas_generator=self.build_atlas_generator(),
            visualizer=self.build_visualizer(),
            config=self.config,
        )
        return pipeline
