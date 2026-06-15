"""Pytest configuration and fixtures."""

import numpy as np
import pytest

from decoder.core.interfaces import (
    BehaviorData,
    BehaviorState,
    NeuralData,
    NeuralState,
)


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(42)


@pytest.fixture(scope="session")
def small_neural_data():
    np.random.seed(42)
    return NeuralData(
        activity=np.random.randn(10, 200),
        sampling_rate=30.0,
    )


@pytest.fixture(scope="session")
def small_behavior_data():
    np.random.seed(42)
    return BehaviorData(
        states=np.random.randint(0, 4, 200),
        embeddings=np.random.randn(200, 384),
        sampling_rate=30.0,
    )


@pytest.fixture(scope="session")
def small_neural_state():
    np.random.seed(42)
    return NeuralState(latent=np.random.randn(200, 5))


@pytest.fixture(scope="session")
def small_behavior_state():
    np.random.seed(42)
    return BehaviorState(latent=np.random.randn(200, 3))
