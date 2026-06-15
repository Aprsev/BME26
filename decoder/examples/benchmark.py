#!/usr/bin/env python
"""
Benchmark script for the Neural-Behavior Association Decoder.

Measures runtime and memory for various data sizes and configurations.
Helps validate scalability for real experimental data.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from decoder.core.factory import DecoderFactory
from decoder.core.interfaces import DecoderConfig
from decoder.utils.data import simulate_behavior_data, simulate_neural_data

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("benchmark")


def benchmark_config(
    n_cells: int,
    n_timepoints: int,
    n_ensembles: int,
    n_behav_states: int,
    neural_dim: int = 20,
    n_permutations: int = 100,
) -> Dict:
    """Run a single benchmark configuration."""
    config = DecoderConfig(
        neural_dim=neural_dim,
        n_ensembles=n_ensembles,
        alignment_n_components=min(10, neural_dim),
        window_size=min(200, n_timepoints // 5),
        step_size=min(50, n_timepoints // 20),
        n_permutations=n_permutations,
        random_state=42,
    )

    np.random.seed(42)
    neural = simulate_neural_data(
        n_cells=n_cells,
        n_timepoints=n_timepoints,
        n_ensembles=n_ensembles,
        random_state=42,
    )
    behav = simulate_behavior_data(
        n_timepoints=n_timepoints,
        n_states=n_behav_states,
        n_ensembles=n_ensembles,
        ensemble_activity=neural.activity[:n_ensembles].T,
        random_state=42,
    )

    factory = DecoderFactory(config)
    pipeline = factory.build_full_pipeline()

    t0 = time.time()
    result = pipeline.fit_transform(neural, behav)
    elapsed = time.time() - t0

    n_sig = (
        np.sum(result.static_association.significant)
        if result.static_association.significant is not None
        else 0
    )

    return {
        "n_cells": n_cells,
        "n_timepoints": n_timepoints,
        "n_ensembles": n_ensembles,
        "n_behav_states": n_behav_states,
        "neural_dim": neural_dim,
        "runtime_sec": round(elapsed, 2),
        "n_sig_associations": int(n_sig),
        "association_shape": str(result.static_association.matrix.shape),
    }


def run_all_benchmarks() -> pd.DataFrame:
    """Run benchmarks across a range of configurations."""
    configurations = [
        # (n_cells, n_timepoints, n_ensembles, n_behav_states)
        (20, 500, 3, 4),
        (50, 1000, 5, 6),
        (100, 2000, 10, 8),
        (200, 5000, 15, 12),
    ]

    results = []
    for cfg in configurations:
        print(f"Benchmarking: {cfg[0]} cells, {cfg[1]} timepoints, {cfg[2]} ensembles...")
        try:
            res = benchmark_config(*cfg)
            results.append(res)
            print(f"  Runtime: {res['runtime_sec']:.2f}s")
        except Exception as e:
            print(f"  FAILED: {e}")

    return pd.DataFrame(results)


def main():
    print("=" * 60)
    print("  Neural-Behavior Decoder — Benchmark")
    print("=" * 60)

    df = run_all_benchmarks()

    print("\nResults:")
    print(df.to_string(index=False))

    # Save
    output_path = Path("benchmark_results.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

    return df


if __name__ == "__main__":
    main()
