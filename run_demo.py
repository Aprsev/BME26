#!/usr/bin/env python
"""
BME26 — Demo Pipeline Runner

Loads demo neural data (C.csv + S.csv) from a session folder,
generates random behavior labels as a placeholder, and runs
the full 7-step Neural-Behavior Association Decoder pipeline.

Usage:
    python run_demo.py                     # uses demo/1
    python run_demo.py --session 2         # uses demo/2
    python run_demo.py --session 3         # uses demo/3
    python run_demo.py --n-states 12       # custom number of behavior states
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

from decoder.core.factory import DecoderFactory
from decoder.core.interfaces import BehaviorData, DecoderConfig
from decoder.utils.data import load_neural_data_from_demo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("demo")


def generate_behavior_labels(
    n_timepoints: int,
    n_states: int = 8,
    random_state: int = 42,
) -> BehaviorData:
    """Generate synthetic behavior data with Markov-chain state transitions.

    This is a placeholder until real behavior data is available.
    Produces discrete state labels + random 384-D embeddings structured
    around those states.
    """
    rng = np.random.default_rng(random_state)
    T = n_timepoints

    # --- Markov chain state sequence ---
    trans = np.ones((n_states, n_states)) * 0.03
    np.fill_diagonal(trans, 0.97 - 0.03 * (n_states - 1))
    trans /= trans.sum(axis=1, keepdims=True)

    states = np.zeros(T, dtype=np.int64)
    current = rng.integers(0, n_states)
    for t in range(T):
        states[t] = current
        if rng.random() < 0.03:
            current = rng.choice(n_states, p=trans[current])

    # --- 384-D embeddings with state-specific structure ---
    embed_dim = 384
    embeddings = rng.normal(0, 0.5, (T, embed_dim))
    for s in range(n_states):
        mask = states == s
        n = mask.sum()
        if n > 0:
            embeddings[mask] += rng.normal(0.3 * s / n_states, 0.2, (n, embed_dim))

    logger.info(
        f"Generated behavior labels: {T} frames, {n_states} states, "
        f"{embed_dim}D embeddings"
    )
    return BehaviorData(
        states=states,
        embeddings=embeddings,
        state_labels={i: f"state_{i}" for i in range(n_states)},
        sampling_rate=30.0,
    )


def main():
    parser = argparse.ArgumentParser(description="Run BME26 demo pipeline")
    parser.add_argument(
        "--session", "-s",
        type=str,
        default="1",
        help="Demo session folder (1, 2, or 3)  [default: 1]",
    )
    parser.add_argument(
        "--n-states",
        type=int,
        default=8,
        help="Number of synthetic behavior states  [default: 8]",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=200,
        help="Permutations for statistical validation (lower = faster)  [default: 200]",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: minimal iterations for fast testing",
    )
    args = parser.parse_args()

    session_dir = Path("demo") / args.session
    if not (session_dir / "C.csv").exists():
        logger.error(f"Session directory not found: {session_dir}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("BME26 — Neural-Behavior Association Decoder Demo")
    logger.info("=" * 60)

    # ── Step 0: Load neural data ──────────────────────────────────────────
    logger.info("[0/7] Loading neural data from %s ...", session_dir)
    t0 = time.perf_counter()
    neural = load_neural_data_from_demo(session_dir, sampling_rate=30.0)
    logger.info(
        "  → %d cells × %d frames  (%.1f s)",
        neural.n_cells,
        neural.n_timepoints,
        time.perf_counter() - t0,
    )
    logger.info(
        "  → Calcium: [%.3f, %.3f]  |  Spikes: [%.3f, %.3f]",
        neural.activity.min(),
        neural.activity.max(),
        neural.spikes.min() if neural.spikes is not None else 0,
        neural.spikes.max() if neural.spikes is not None else 0,
    )

    # ── Step 0: Generate behavior labels ──────────────────────────────────
    logger.info("[0/7] Generating behavior labels (%d states) ...", args.n_states)
    t0 = time.perf_counter()
    behavior = generate_behavior_labels(
        n_timepoints=neural.n_timepoints,
        n_states=args.n_states,
        random_state=42,
    )
    logger.info(
        "  → %d frames, %d states, %d-D embeddings  (%.1f s)",
        behavior.n_timepoints,
        behavior.n_states,
        behavior.embedding_dim,
        time.perf_counter() - t0,
    )
    state_dist = np.bincount(behavior.states)
    logger.info("  → State distribution: %s", state_dist.tolist())

    # ── Configure pipeline ────────────────────────────────────────────────
    if args.quick:
        config = DecoderConfig(
            neural_dim=min(10, neural.n_cells),
            n_ensembles=min(4, neural.n_cells),
            alignment_n_components=min(3, neural.n_cells),
            window_size=200,
            step_size=100,
            n_permutations=20,
            bootstrap_n=30,
        )
    else:
        config = DecoderConfig(
            neural_dim=min(20, neural.n_cells),
            n_ensembles=min(10, neural.n_cells),
            alignment_n_components=min(5, neural.n_cells),
            window_size=150,
            step_size=30,
            n_permutations=args.n_permutations,
            bootstrap_n=200,
        )

    logger.info("Config: neural_dim=%d, n_ensembles=%d, n_permutations=%d",
                config.neural_dim, config.n_ensembles, config.n_permutations)

    # ── Build pipeline ────────────────────────────────────────────────────
    logger.info("[1/7] Building pipeline ...")
    t0 = time.perf_counter()
    factory = DecoderFactory(config)
    pipeline = factory.build_full_pipeline()
    logger.info("  → Pipeline built  (%.2f s)", time.perf_counter() - t0)

    # ── Run pipeline ──────────────────────────────────────────────────────
    logger.info("[2/7] Running 7-step pipeline ...")
    t_start = time.perf_counter()
    result = pipeline.fit_transform(neural, behavior)
    elapsed = time.perf_counter() - t_start
    logger.info("  → Pipeline complete in %.1f s", elapsed)

    # ── Results summary ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("RESULTS")
    logger.info("=" * 60)

    if result.neural_state:
        logger.info("  Neural latent dim:    %d", result.neural_state.latent_dim)
    if result.behavior_state:
        logger.info("  Behavior latent dim:  %d", result.behavior_state.latent_dim)
    if result.ensemble_activity:
        logger.info("  Ensembles discovered: %d", result.ensemble_activity.n_ensembles)

    if result.static_association is not None:
        assoc = result.static_association
        n_sig = assoc.significant.sum() if assoc.significant is not None else 0
        n_total = assoc.matrix.size
        logger.info("  Association matrix:   (%d, %d)", assoc.n_neural, assoc.n_behavior)
        logger.info("  Significant pairs:    %d / %d (%.1f%%)",
                    n_sig, n_total, 100 * n_sig / n_total if n_total else 0)

    if result.atlas is not None:
        atlas = result.atlas
        n_edges = atlas.graph.number_of_edges() if atlas.graph else 0
        logger.info("  Atlas nodes:          %d ensembles → %d behaviors",
                    len(atlas.ensemble_labels), len(atlas.behavior_labels))
        logger.info("  Atlas edges:          %d", n_edges)

    # ── Generate figures ─────────────────────────────────────────────────
    logger.info("[3/7] Generating visualizations ...")
    try:
        pipeline.visualize(plot_type="all")
        logger.info("  → Figures saved to ./figures/")
    except Exception as e:
        logger.warning("  → Visualization failed (non-critical): %s", e)

    logger.info("=" * 60)
    logger.info("Demo finished successfully in %.1f seconds", elapsed)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
