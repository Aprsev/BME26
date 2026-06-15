"""Data loading, simulation, and preprocessing utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray
from scipy import signal
from scipy.interpolate import interp1d

from decoder.core.interfaces import BehaviorData, NeuralData

logger = logging.getLogger(__name__)


def simulate_neural_data(
    n_cells: int = 50,
    n_timepoints: int = 3000,
    n_ensembles: int = 5,
    noise_level: float = 0.3,
    sampling_rate: float = 30.0,
    random_state: int = 42,
) -> NeuralData:
    """Simulate realistic neural activity with ensemble structure.

    Generates calcium-like traces with:
    - Multiple neural ensembles with shared temporal dynamics
    - Sparse event-like activity
    - Realistic noise
    - Smooth calcium decay
    """
    rng = np.random.default_rng(random_state)
    T = n_timepoints
    N = n_cells

    # Assign cells to ensembles
    ensemble_assignments = rng.choice(n_ensembles, size=N)
    ensemble_activity = np.zeros((n_ensembles, T))

    # Each ensemble has a smooth temporal profile with events
    for e in range(n_ensembles):
        # Base slow oscillation
        t = np.arange(T)
        freq = rng.uniform(0.5, 3.0)  # 0.5-3 Hz
        phase = rng.uniform(0, 2 * np.pi)
        ensemble_activity[e] = 0.5 * np.sin(2 * np.pi * freq * t / sampling_rate + phase)

        # Sparse events (Poisson-like)
        n_events = rng.poisson(T / (50 + rng.integers(10, 50)))
        event_times = rng.choice(T, size=min(n_events, T), replace=False)
        for et in event_times:
            # Event with exponential decay
            decay = np.exp(-np.arange(min(30, T - et)) / 5.0)
            ensemble_activity[e, et : min(et + 30, T)] += 1.5 * decay[: min(30, T - et)]

        # Add jitter
        ensemble_activity[e] += rng.normal(0, 0.1, T)

    # Build cell activity from ensembles
    activity = np.zeros((N, T))
    for i in range(N):
        e = ensemble_assignments[i]
        cell_weight = rng.uniform(0.5, 1.5)
        activity[i] = cell_weight * ensemble_activity[e]

        # Add cell-specific noise
        activity[i] += rng.normal(0, noise_level, T)

        # Calcium-like slow decay (smooth)
        activity[i] = signal.savgol_filter(activity[i], window_length=7, polyorder=2)

    # Ensure non-negative (calcium traces)
    activity = np.maximum(activity, 0)

    # Cell types
    cell_types = np.array(
        ["neuron"] * int(N * 0.8) + ["astrocyte"] * (N - int(N * 0.8))
    )
    rng.shuffle(cell_types)

    cell_ids = [f"cell_{i}" for i in range(N)]

    logger.info(
        f"Simulated neural data: {N} cells × {T} timepoints, "
        f"{n_ensembles} ground-truth ensembles"
    )

    return NeuralData(
        activity=activity,
        cell_ids=cell_ids,
        cell_types=cell_types,
        sampling_rate=sampling_rate,
    )


def simulate_behavior_data(
    n_timepoints: int = 3000,
    n_states: int = 6,
    embedding_dim: int = 384,
    n_ensembles: int = 5,
    ensemble_activity: Optional[NDArray] = None,
    noise_level: float = 0.5,
    sampling_rate: float = 30.0,
    random_state: int = 42,
) -> BehaviorData:
    """Simulate behavior data with realistic state transitions and embeddings.

    If ensemble_activity is provided, behavior will be partially coupled
    to neural ensembles (for testing the decoder).
    """
    rng = np.random.default_rng(random_state)
    T = n_timepoints

    # Generate state sequence with realistic transition dynamics
    # using a simple Markov chain
    transition_matrix = np.ones((n_states, n_states)) * 0.05
    np.fill_diagonal(transition_matrix, 0.95 - 0.05 * (n_states - 1))
    transition_matrix /= transition_matrix.sum(axis=1, keepdims=True)

    states = np.zeros(T, dtype=np.int64)
    current_state = rng.integers(0, n_states)
    for t in range(T):
        states[t] = current_state
        if rng.random() < 0.05:  # 5% chance to transition
            current_state = rng.choice(n_states, p=transition_matrix[current_state])

    # Generate embeddings with structure
    # If we have ensemble activity, make behavior partially driven by neural
    if ensemble_activity is not None and n_ensembles > 0:
        # Project ensemble activity to behavior-relevant dimensions
        ens_act = ensemble_activity  # (T, n_ensembles)
        # Some behavioral dimensions are driven by neural ensembles
        coupling_strength = 0.3
        behavior_driven_dims = min(embedding_dim, n_ensembles * 10)

        embeddings = np.zeros((T, embedding_dim))
        for d in range(behavior_driven_dims):
            e_idx = d % n_ensembles
            embeddings[:, d] = coupling_strength * ens_act[:, e_idx]
            embeddings[:, d] += rng.normal(0, noise_level, T)

        # Remaining dims are pure noise
        for d in range(behavior_driven_dims, embedding_dim):
            embeddings[:, d] = rng.normal(0, noise_level, T)
    else:
        embeddings = rng.normal(0, 1.0, (T, embedding_dim))

    # Add state-specific structure to embeddings
    for s in range(n_states):
        state_mask = states == s
        n_state = state_mask.sum()
        if n_state > 0:
            embeddings[state_mask] += rng.normal(0, 0.3, (n_state, embedding_dim))

    logger.info(
        f"Simulated behavior data: {T} timepoints, {n_states} states, "
        f"{embedding_dim}D embeddings"
    )

    return BehaviorData(
        states=states,
        embeddings=embeddings,
        state_labels={i: f"Behavior_S{i}" for i in range(n_states)},
        sampling_rate=sampling_rate,
    )


def align_timeseries(
    neural_data: NeuralData, behavior_data: BehaviorData
) -> Tuple[NeuralData, BehaviorData]:
    """Align neural and behavior time series to the same time base.

    Handles different sampling rates by interpolation.
    """
    if neural_data.sampling_rate == behavior_data.sampling_rate:
        min_T = min(neural_data.n_timepoints, behavior_data.n_timepoints)
        return (
            NeuralData(
                activity=neural_data.activity[:, :min_T],
                cell_ids=neural_data.cell_ids,
                cell_types=neural_data.cell_types,
                sampling_rate=neural_data.sampling_rate,
            ),
            BehaviorData(
                states=behavior_data.states[:min_T],
                embeddings=behavior_data.embeddings[:min_T],
                state_labels=behavior_data.state_labels,
                sampling_rate=behavior_data.sampling_rate,
            ),
        )

    logger.warning(
        f"Sampling rates differ: neural={neural_data.sampling_rate}Hz, "
        f"behavior={behavior_data.sampling_rate}Hz. Resampling..."
    )

    # Use the higher sampling rate as target
    target_rate = max(neural_data.sampling_rate, behavior_data.sampling_rate)
    target_T = int(
        max(
            neural_data.n_timepoints / neural_data.sampling_rate,
            behavior_data.n_timepoints / behavior_data.sampling_rate,
        )
        * target_rate
    )

    # Interpolate neural
    old_time = np.arange(neural_data.n_timepoints) / neural_data.sampling_rate
    new_time = np.arange(target_T) / target_rate
    neural_interp = interp1d(old_time, neural_data.activity, axis=1,
                             bounds_error=False, fill_value=0)
    neural_resampled = neural_interp(new_time)

    # Interpolate behavior embeddings
    old_time_b = np.arange(behavior_data.n_timepoints) / behavior_data.sampling_rate
    behav_interp = interp1d(old_time_b, behavior_data.embeddings, axis=0,
                            bounds_error=False, fill_value=0)
    embed_resampled = behav_interp(new_time)

    # Nearest neighbor for discrete states
    state_interp = interp1d(old_time_b, behavior_data.states, axis=0,
                            kind="nearest", bounds_error=False, fill_value=0)
    states_resampled = state_interp(new_time).astype(np.int64)

    return (
        NeuralData(
            activity=neural_resampled,
            cell_ids=neural_data.cell_ids,
            cell_types=neural_data.cell_types,
            sampling_rate=target_rate,
        ),
        BehaviorData(
            states=states_resampled,
            embeddings=embed_resampled,
            state_labels=behavior_data.state_labels,
            sampling_rate=target_rate,
        ),
    )


def load_neural_data(filepath: Union[str, Path]) -> NeuralData:
    """Load neural data from file (NPZ, CSV, HDF5)."""
    filepath = Path(filepath)
    ext = filepath.suffix.lower()

    if ext == ".npz":
        data = np.load(filepath)
        return NeuralData(activity=data["activity"])
    elif ext == ".csv":
        import pandas as pd

        df = pd.read_csv(filepath)
        return NeuralData(activity=df.values.T.astype(np.float64))
    elif ext == ".h5":
        import h5py

        with h5py.File(filepath, "r") as f:
            activity = f["activity"][:]
        return NeuralData(activity=activity)
    else:
        raise ValueError(f"Unsupported file format: {ext}")


def load_behavior_data(filepath: Union[str, Path]) -> BehaviorData:
    """Load behavior data from file (NPZ, CSV, HDF5)."""
    filepath = Path(filepath)
    ext = filepath.suffix.lower()

    if ext == ".npz":
        data = np.load(filepath)
        return BehaviorData(
            states=data["states"],
            embeddings=data["embeddings"],
        )
    elif ext == ".csv":
        import pandas as pd

        df = pd.read_csv(filepath)
        return BehaviorData(
            states=df["state"].values,
            embeddings=df.drop(columns=["state"]).values,
        )
    elif ext == ".h5":
        import h5py

        with h5py.File(filepath, "r") as f:
            return BehaviorData(
                states=f["states"][:],
                embeddings=f["embeddings"][:],
            )
    else:
        raise ValueError(f"Unsupported file format: {ext}")
