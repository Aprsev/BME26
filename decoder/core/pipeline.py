"""Full decoder pipeline orchestrating all components."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from decoder.core.base import BaseDecoder
from decoder.core.interfaces import (
    AssociationMatrix,
    AssociationResult,
    BehaviorData,
    BehaviorState,
    DecoderConfig,
    EnsembleActivity,
    IAtlasGenerator,
    ICrossModalAligner,
    IDynamicAnalyzer,
    IEnsembleDiscovery,
    IStatisticalValidator,
    IStateSpaceBuilder,
    IVisualizer,
    NeuralBehaviorAtlas,
    NeuralData,
    NeuralState,
)

logger = logging.getLogger(__name__)


class DecoderPipeline(BaseDecoder):
    """Orchestrates the full 7-step Neural-Behavior Association pipeline."""

    def __init__(
        self,
        state_space_builder: IStateSpaceBuilder,
        behavior_space_builder: IStateSpaceBuilder,
        ensemble_discovery: IEnsembleDiscovery,
        cross_modal_aligner: ICrossModalAligner,
        dynamic_analyzer: IDynamicAnalyzer,
        statistical_validator: IStatisticalValidator,
        atlas_generator: IAtlasGenerator,
        visualizer: Optional[IVisualizer] = None,
        config: Optional[DecoderConfig] = None,
    ):
        self.state_space_builder = state_space_builder
        self.behavior_space_builder = behavior_space_builder
        self.ensemble_discovery = ensemble_discovery
        self.cross_modal_aligner = cross_modal_aligner
        self.dynamic_analyzer = dynamic_analyzer
        self.statistical_validator = statistical_validator
        self.atlas_generator = atlas_generator
        self.visualizer = visualizer
        self.config = config or DecoderConfig()
        self._fitted = False

        # Stored results
        self.neural_state_: Optional[NeuralState] = None
        self.behavior_state_: Optional[BehaviorState] = None
        self.ensemble_activity_: Optional[EnsembleActivity] = None
        self.association_: Optional[AssociationMatrix] = None
        self.dynamic_associations_: Optional[List[AssociationMatrix]] = None
        self.atlas_: Optional[NeuralBehaviorAtlas] = None
        self.time_windows_: Optional[List[Tuple[int, int]]] = None
        self.result_: Optional[AssociationResult] = None

    def fit(
        self, neural_data: NeuralData, behavior_data: BehaviorData
    ) -> "DecoderPipeline":
        """Run the full 7-step pipeline."""
        logger.info("=" * 60)
        logger.info("Neural-Behavior Association Decoder Pipeline")
        logger.info("=" * 60)

        # Step 1: Build Neural State Space
        logger.info("[Step 1/7] Building neural state space...")
        self.state_space_builder.fit(neural_data.activity.T)  # (T, N)
        neural_latent = self.state_space_builder.transform(neural_data.activity.T)
        self.neural_state_ = NeuralState(
            latent=neural_latent,
            method=self.config.neural_method,
        )
        logger.info(
            f"  Neural latent: {self.neural_state_.latent.shape} "
            f"(explained var: {getattr(self.state_space_builder, 'explained_variance_ratio_', 'N/A')})"
        )

        # Step 2: Discover Neural Ensembles
        logger.info("[Step 2/7] Discovering neural ensembles...")
        self.ensemble_discovery.fit(neural_data)
        self.ensemble_activity_ = self.ensemble_discovery.transform(neural_data)
        logger.info(f"  Discovered {self.ensemble_activity_.n_ensembles} ensembles")

        # Step 3: Build Behavior State Space
        logger.info("[Step 3/7] Building behavior state space...")
        self.behavior_space_builder.fit(behavior_data.embeddings)
        behavior_latent = self.behavior_space_builder.transform(
            behavior_data.embeddings
        )
        self.behavior_state_ = BehaviorState(
            latent=behavior_latent,
            method=self.config.behavior_method,
            cluster_labels=behavior_data.states,
        )
        logger.info(f"  Behavior latent: {self.behavior_state_.latent.shape}")

        # Step 4: Cross-modal Alignment
        logger.info("[Step 4/7] Computing cross-modal alignment...")
        self.cross_modal_aligner.fit(
            self.neural_state_, self.behavior_state_
        )
        self.association_ = self.cross_modal_aligner.transform(
            self.neural_state_, self.behavior_state_
        )
        logger.info(
            f"  Association matrix: {self.association_.matrix.shape}"
        )

        # Step 5: Dynamic Association Analysis
        logger.info("[Step 5/7] Running dynamic association analysis...")
        self.dynamic_associations_, self.time_windows_ = (
            self.dynamic_analyzer.analyze(
                self.neural_state_, self.behavior_state_
            )
        )
        logger.info(
            f"  Computed {len(self.dynamic_associations_)} time windows"
        )

        # Step 6: Statistical Validation
        logger.info("[Step 6/7] Performing statistical validation...")
        self.association_ = self.statistical_validator.validate(
            self.association_, neural_data=neural_data, behavior_data=behavior_data
        )
        n_sig = (
            np.sum(self.association_.significant)
            if self.association_.significant is not None
            else 0
        )
        logger.info(f"  Significant associations: {n_sig}")

        # Step 7: Generate Neural-Behavior Atlas
        logger.info("[Step 7/7] Generating Neural-Behavior Atlas...")
        self.atlas_ = self.atlas_generator.generate(
            ensemble_activity=self.ensemble_activity_,
            association=self.association_,
            behavior_labels=[
                behavior_data.state_labels.get(i, f"state_{i}")
                for i in range(len(np.unique(behavior_data.states)))
            ],
            behavior_embeddings=behavior_data.embeddings,
            behavior_states=behavior_data.states,
        )
        logger.info(f"  Atlas: {self.atlas_.ensemble_labels} × {self.atlas_.behavior_labels}")

        # Build result
        self.result_ = AssociationResult(
            static_association=self.association_,
            dynamic_associations=self.dynamic_associations_,
            time_windows=self.time_windows_,
            neural_state=self.neural_state_,
            behavior_state=self.behavior_state_,
            ensemble_activity=self.ensemble_activity_,
            atlas=self.atlas_,
            metadata={
                "config": self.config,
                "n_cells": neural_data.n_cells,
                "n_timepoints": neural_data.n_timepoints,
                "n_behavior_states": behavior_data.n_states,
            },
        )

        self._fitted = True
        logger.info("=" * 60)
        logger.info("Pipeline complete!")
        logger.info("=" * 60)

        return self

    def transform(
        self, neural_data: NeuralData, behavior_data: BehaviorData
    ) -> AssociationResult:
        """Transform new data through fitted pipeline (steps 4-7)."""
        if not self._fitted:
            raise RuntimeError("Pipeline must be fitted before transform.")

        neural_activity = neural_data.activity.T
        neural_latent = self.state_space_builder.transform(neural_activity)
        neural_state = NeuralState(latent=neural_latent)

        ensemble_activity = self.ensemble_discovery.transform(neural_data)

        behavior_latent = self.behavior_space_builder.transform(
            behavior_data.embeddings
        )
        behavior_state = BehaviorState(latent=behavior_latent)

        association = self.cross_modal_aligner.transform(
            neural_state, behavior_state
        )
        association = self.statistical_validator.validate(
            association, neural_data=neural_data, behavior_data=behavior_data
        )

        atlas = self.atlas_generator.generate(
            ensemble_activity=ensemble_activity,
            association=association,
            behavior_labels=[
                behavior_data.state_labels.get(i, f"state_{i}")
                for i in range(len(np.unique(behavior_data.states)))
            ],
            behavior_embeddings=behavior_data.embeddings,
            behavior_states=behavior_data.states,
        )

        return AssociationResult(
            static_association=association,
            neural_state=neural_state,
            behavior_state=behavior_state,
            ensemble_activity=ensemble_activity,
            atlas=atlas,
        )

    def fit_transform(
        self, neural_data: NeuralData, behavior_data: BehaviorData
    ) -> AssociationResult:
        self.fit(neural_data, behavior_data)
        return self.result_

    def visualize(self, plot_type: str = "all", **kwargs):
        """Generate visualizations from fitted pipeline."""
        if not self._fitted or self.visualizer is None:
            logger.warning("Pipeline not fitted or no visualizer available.")
            return

        viz = self.visualizer

        if plot_type in ("all", "neural_manifold"):
            viz.plot_neural_manifold(self.neural_state_, show=False)

        if plot_type in ("all", "behavior_manifold"):
            viz.plot_behavior_manifold(self.behavior_state_, show=False)

        if plot_type in ("all", "association_heatmap"):
            viz.plot_association_heatmap(self.association_, show=False)

        if plot_type in ("all", "dynamic_trajectory"):
            viz.plot_dynamic_trajectory(self.neural_state_, self.behavior_state_, show=False)

        if plot_type in ("all", "ensemble_activity"):
            viz.plot_ensemble_activity(self.ensemble_activity_, show=False)

        if plot_type in ("all", "atlas"):
            viz.plot_atlas(self.atlas_, show=False)

    @property
    def result(self) -> Optional[AssociationResult]:
        return self.result_
