#!/usr/bin/env python
"""
Quick smoke test for the BME26 decoder using demo neural data
and randomly generated behavior labels.
"""

import logging
import time

import numpy as np

from decoder.core.factory import DecoderFactory
from decoder.core.interfaces import BehaviorData, DecoderConfig
from decoder.utils.data import load_neural_data_from_demo

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("test")


def main():
    log.info("=" * 60)
    log.info("BME26 — Quick Smoke Test")
    log.info("=" * 60)

    # 1. Load demo neural data
    log.info("\n[1] Loading neural data from demo/1 ...")
    t0 = time.perf_counter()
    neural = load_neural_data_from_demo("demo/1", sampling_rate=30.0)
    log.info(f"    {neural.n_cells} cells × {neural.n_timepoints} frames  ({time.perf_counter()-t0:.1f}s)")
    log.info(f"    calcium [{neural.activity.min():.3f}, {neural.activity.max():.3f}]")
    log.info(f"    spikes  [{neural.spikes.min():.3f}, {neural.spikes.max():.3f}]")

    # 2. Generate random behavior labels
    log.info("\n[2] Generating random behavior labels (6 states) ...")
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    T = neural.n_timepoints
    n_states = 6

    states = np.zeros(T, dtype=np.int64)
    curr = 0
    for t in range(T):
        states[t] = curr
        if rng.random() < 0.02:
            curr = rng.integers(0, n_states)

    embeddings = rng.normal(0, 0.5, (T, 384))
    for s in range(n_states):
        mask = states == s
        embeddings[mask] += rng.normal(0.3 * s / n_states, 0.2, (mask.sum(), 384))

    behavior = BehaviorData(
        states=states,
        embeddings=embeddings,
        state_labels={i: f"state_{i}" for i in range(n_states)},
        sampling_rate=30.0,
    )
    log.info(f"    {behavior.n_timepoints} frames, {behavior.n_states} states  ({time.perf_counter()-t0:.1f}s)")

    # 3. Minimal config (very quick)
    log.info("\n[3] Configuring pipeline (minimal settings) ...")
    config = DecoderConfig(
        neural_dim=8,
        n_ensembles=3,
        alignment_n_components=3,
        window_size=300,
        step_size=150,
        n_permutations=10,
        bootstrap_n=10,
    )

    # 4. Build pipeline
    log.info("\n[4] Building pipeline ...")
    t0 = time.perf_counter()
    factory = DecoderFactory(config)
    pipeline = factory.build_full_pipeline()
    log.info(f"    Done  ({time.perf_counter()-t0:.2f}s)")

    # 5. Run pipeline
    log.info("\n[5] Running 7-step pipeline ...")
    t_start = time.perf_counter()
    result = pipeline.fit_transform(neural, behavior)
    elapsed = time.perf_counter() - t_start
    log.info(f"    Pipeline complete in {elapsed:.1f}s")

    # 6. Results
    log.info("\n" + "=" * 60)
    log.info("RESULTS")
    log.info("=" * 60)
    if result.neural_state:
        log.info(f"  Neural latent dim:    {result.neural_state.latent_dim}")
    if result.behavior_state:
        log.info(f"  Behavior latent dim:  {result.behavior_state.latent_dim}")
    if result.ensemble_activity:
        log.info(f"  Ensembles discovered: {result.ensemble_activity.n_ensembles}")
    if result.static_association is not None:
        a = result.static_association
        n_sig = a.significant.sum() if a.significant is not None else 0
        log.info(f"  Association matrix:   ({a.n_neural}, {a.n_behavior})")
        log.info(f"  Significant pairs:    {n_sig} / {a.matrix.size}")
    if result.atlas is not None:
        g = result.atlas.graph
        log.info(f"  Atlas edges:          {g.number_of_edges() if g else 0}")

    # 7. Visualize
    log.info("\n[6] Generating visualizations ...")
    try:
        pipeline.visualize(plot_type="all")
        log.info("    Figures saved to ./figures/")
    except Exception as e:
        log.warning(f"    Visualization skipped: {e}")

    log.info("\n" + "=" * 60)
    log.info("SMOKE TEST PASSED!")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
