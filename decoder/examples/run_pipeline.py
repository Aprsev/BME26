#!/usr/bin/env python
"""
End-to-end example: run the full Neural-Behavior Association Decoder pipeline.

This script:
1. Simulates neural activity with ensemble structure
2. Simulates behavior with partial neural coupling
3. Runs the full 7-step decoder pipeline
4. Generates all visualizations and the Neural-Behavior Atlas

Usage:
    python examples/run_pipeline.py
"""

import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from decoder.configs.schema import DecoderSettings
from decoder.core.factory import DecoderFactory
from decoder.utils.data import align_timeseries, simulate_behavior_data, simulate_neural_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("example")


def main():
    print("=" * 70)
    print("  Neural-Behavior Association Decoder — Demo")
    print("=" * 70)

    # ── Configuration ──────────────────────────────────────────
    settings = DecoderSettings(
        neural={"dim": 10, "method": "pca", "whiten": True},
        behavior={"dim": 8, "method": "pca"},
        ensemble={"method": "nmf", "n_ensembles": 6, "alpha": 0.1},
        alignment={"method": "cca", "n_components": 5},
        dynamic={"window_size": 150, "step_size": 30},
        statistics={
            "n_permutations": 500,
            "alpha": 0.05,
            "fdr_method": "benjamini_hochberg",
            "bootstrap_n": 200,
        },
        visualization={"output_dir": "figures"},
        random_state=42,
    )

    config = settings.to_decoder_config()

    # ── Step 0: Generate / Load Data ───────────────────────────
    logger.info("Generating simulated neural and behavior data...")
    np.random.seed(42)

    neural = simulate_neural_data(
        n_cells=50,
        n_timepoints=3000,
        n_ensembles=6,
        noise_level=0.3,
        random_state=42,
    )

    # Couple behavior to neural ensembles for realistic test
    ensemble_act = neural.activity[:6].T
    behav = simulate_behavior_data(
        n_timepoints=3000,
        n_states=8,
        n_ensembles=6,
        ensemble_activity=ensemble_act,
        noise_level=0.5,
        random_state=42,
    )

    # Align time series
    neural, behav = align_timeseries(neural, behav)
    logger.info(f"  Neural: {neural.n_cells} cells × {neural.n_timepoints} timepoints")
    logger.info(f"  Behavior: {behav.n_states} states × {behav.n_timepoints} timepoints")

    # ── Run Pipeline ───────────────────────────────────────────
    logger.info("Building decoder pipeline...")
    factory = DecoderFactory(config)
    pipeline = factory.build_full_pipeline()

    logger.info("Running full pipeline...")
    t0 = time.time()
    result = pipeline.fit_transform(neural, behav)
    elapsed = time.time() - t0
    logger.info(f"Pipeline completed in {elapsed:.2f}s")

    # ── Results Summary ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Neural latent dim:   {result.neural_state.latent_dim}")
    print(f"  Behavior latent dim: {result.behavior_state.latent_dim}")
    print(f"  Ensembles discovered: {result.ensemble_activity.n_ensembles}")
    print(f"  Association matrix:  {result.static_association.matrix.shape}")
    n_sig = np.sum(result.static_association.significant) if result.static_association.significant is not None else 0
    print(f"  Significant associations: {n_sig} / {result.static_association.matrix.size}")
    print(f"  Atlas ensemble nodes: {len(result.atlas.ensemble_labels)}")
    print(f"  Atlas behavior nodes: {len(result.atlas.behavior_labels)}")
    if result.atlas.graph:
        print(f"  Atlas edges: {result.atlas.graph.number_of_edges()}")

    # ── Visualizations ─────────────────────────────────────────
    logger.info("Generating visualizations...")
    pipeline.visualize(plot_type="all")
    print(f"  Figures saved to: {pipeline.visualizer.output_dir}")

    print("\n" + "=" * 70)
    print("  Demo complete! Check figures/ directory for outputs.")
    print("=" * 70)

    return result


if __name__ == "__main__":
    main()
