"""
Core interfaces and data structures for the Neural-Behavior Association Decoder.

Defines the contracts between all modules using Protocol classes and dataclasses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Tuple

import numpy as np
from numpy.typing import NDArray


# ──────────────────────────────────────────────
# Data Structures
# ──────────────────────────────────────────────


@dataclass
class NeuralData:
    """Neural activity matrix from Module A.

    Shape: (n_cells, n_timepoints) — raw or event-based calcium traces.
    """

    activity: NDArray[np.float64]  # (N_cells, T) — calcium fluorescence traces
    spikes: Optional[NDArray[np.float64]] = None  # (N_cells, T) — deconvolved spikes
    cell_ids: Optional[List[str]] = None
    cell_types: Optional[NDArray[np.str_]] = None  # 'neuron' or 'astrocyte'
    sampling_rate: float = 30.0  # Hz
    time_vector: Optional[NDArray[np.float64]] = None

    def __post_init__(self):
        if self.cell_ids is None:
            self.cell_ids = [f"cell_{i}" for i in range(self.activity.shape[0])]
        if self.time_vector is None:
            self.time_vector = np.arange(self.activity.shape[1]) / self.sampling_rate
        if self.cell_types is None:
            self.cell_types = np.array(["neuron"] * self.activity.shape[0])
        if self.spikes is not None:
            assert self.spikes.shape == self.activity.shape, \
                f"spikes shape {self.spikes.shape} must match activity shape {self.activity.shape}"

    @property
    def n_cells(self) -> int:
        return self.activity.shape[0]

    @property
    def n_timepoints(self) -> int:
        return self.activity.shape[1]


@dataclass
class BehaviorData:
    """Behavioral data from Module B.

    Contains both discrete state sequence and continuous embeddings.
    """

    states: NDArray[np.int64]  # (T,) discrete behavior state labels
    embeddings: NDArray[np.float64]  # (T, D=384) behavior embeddings
    state_labels: Optional[Dict[int, str]] = None
    sampling_rate: float = 30.0  # Hz, must match neural
    time_vector: Optional[NDArray[np.float64]] = None

    def __post_init__(self):
        if self.state_labels is None:
            unique = sorted(np.unique(self.states))
            self.state_labels = {s: f"state_{s}" for s in unique}
        if self.time_vector is None:
            self.time_vector = np.arange(len(self.states)) / self.sampling_rate

    @property
    def n_timepoints(self) -> int:
        return len(self.states)

    @property
    def n_states(self) -> int:
        return len(np.unique(self.states))

    @property
    def embedding_dim(self) -> int:
        return self.embeddings.shape[1]


@dataclass
class NeuralState:
    """Latent neural state representation.

    Shape: (T, K) where K is latent dimensionality.
    """

    latent: NDArray[np.float64]
    explained_variance: Optional[NDArray[np.float64]] = None
    method: str = "pca"

    @property
    def n_timepoints(self) -> int:
        return self.latent.shape[0]

    @property
    def latent_dim(self) -> int:
        return self.latent.shape[1]


@dataclass
class BehaviorState:
    """Behavior latent manifold representation."""

    latent: NDArray[np.float64]
    method: str = "umap"
    cluster_labels: Optional[NDArray[np.int64]] = None

    @property
    def n_timepoints(self) -> int:
        return self.latent.shape[0]

    @property
    def latent_dim(self) -> int:
        return self.latent.shape[1]


@dataclass
class EnsembleActivity:
    """Discovered neural ensemble activity.

    Shape: (T, n_ensembles) — activity of each ensemble over time.
    """

    activity: NDArray[np.float64]  # (T, n_ensembles)
    ensemble_weights: NDArray[np.float64]  # (n_cells, n_ensembles)
    ensemble_indices: List[List[int]]  # cell indices per ensemble
    method: str = "nmf"
    n_ensembles: int = 0

    def __post_init__(self):
        self.n_ensembles = self.activity.shape[1]


@dataclass
class AssociationMatrix:
    """Cross-modal association matrix.

    Shape: (n_neural_states, n_behavior_states) — association strength.
    """

    matrix: NDArray[np.float64]
    p_values: Optional[NDArray[np.float64]] = None
    significant: Optional[NDArray[np.bool_]] = None
    method: str = "canonical_correlation"
    neural_labels: Optional[List[str]] = None
    behavior_labels: Optional[List[str]] = None

    @property
    def n_neural(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_behavior(self) -> int:
        return self.matrix.shape[1]


@dataclass
class AssociationResult:
    """Full association analysis result."""

    static_association: AssociationMatrix
    dynamic_associations: Optional[List[AssociationMatrix]] = None
    time_windows: Optional[List[Tuple[int, int]]] = None
    neural_state: Optional[NeuralState] = None
    behavior_state: Optional[BehaviorState] = None
    ensemble_activity: Optional[EnsembleActivity] = None
    atlas: Optional[NeuralBehaviorAtlas] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NeuralBehaviorAtlas:
    """Final Neural-Behavior Atlas output.

    Nodes: neural ensembles, behavior states
    Edges: association strength, significance
    """

    ensemble_labels: List[str]
    behavior_labels: List[str]
    association_matrix: NDArray[np.float64]
    p_values: NDArray[np.float64]
    significant_mask: NDArray[np.bool_]
    effect_sizes: NDArray[np.float64]
    graph: Any = None  # networkx Graph
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DecoderConfig:
    """Top-level configuration for the decoder pipeline."""

    # Neural state space
    neural_dim: int = 20
    neural_method: str = "pca"
    neural_whiten: bool = True

    # Behavior state space
    behavior_dim: int = 10
    behavior_method: str = "pca"
    behavior_cluster: bool = True
    behavior_n_clusters: int = 10

    # Ensemble discovery
    ensemble_method: str = "nmf"
    n_ensembles: int = 10
    ensemble_alpha: float = 0.01  # sparsity for NMF

    # Cross-modal alignment
    alignment_method: str = "cca"
    alignment_n_components: int = 5

    # Dynamic analysis
    window_size: int = 100  # frames
    step_size: int = 20  # frames
    correlation_method: str = "pearson"

    # Statistical validation
    n_permutations: int = 1000
    alpha: float = 0.05
    fdr_method: str = "benjamini_hochberg"
    bootstrap_n: int = 500
    bootstrap_ci: float = 0.95

    # Random seed
    random_state: int = 42


# ──────────────────────────────────────────────
# Protocol Interfaces (contracts)
# ──────────────────────────────────────────────


class IStateSpaceBuilder(Protocol):
    """Build latent state spaces from neural or behavioral data."""

    def fit(self, data: Any, **kwargs) -> IStateSpaceBuilder:
        ...

    def transform(self, data: Any) -> Any:
        ...


class IEnsembleDiscovery(Protocol):
    """Discover neural ensembles from population activity."""

    def fit(self, neural_data: NeuralData, **kwargs) -> IEnsembleDiscovery:
        ...

    def transform(self, neural_data: NeuralData) -> EnsembleActivity:
        ...


class ICrossModalAligner(Protocol):
    """Align neural and behavior latent spaces."""

    def fit(
        self, neural_state: NeuralState, behavior_state: BehaviorState, **kwargs
    ) -> ICrossModalAligner:
        ...

    def transform(
        self, neural_state: NeuralState, behavior_state: BehaviorState
    ) -> AssociationMatrix:
        ...


class IDynamicAnalyzer(Protocol):
    """Analyze time-varying neural-behavior associations."""

    def analyze(
        self,
        neural_state: NeuralState,
        behavior_state: BehaviorState,
    ) -> List[AssociationMatrix]:
        ...


class IStatisticalValidator(Protocol):
    """Validate associations with statistical rigor."""

    def validate(
        self, association: AssociationMatrix, **kwargs
    ) -> AssociationMatrix:
        ...


class IAtlasGenerator(Protocol):
    """Generate the Neural-Behavior Atlas."""

    def generate(
        self,
        ensemble_activity: EnsembleActivity,
        association: AssociationMatrix,
        behavior_labels: List[str],
    ) -> NeuralBehaviorAtlas:
        ...


class IVisualizer(Protocol):
    """Visualization interface."""

    def plot_neural_manifold(self, neural_state: NeuralState, **kwargs) -> Any:
        ...

    def plot_behavior_manifold(self, behavior_state: BehaviorState, **kwargs) -> Any:
        ...

    def plot_association_heatmap(self, association: AssociationMatrix, **kwargs) -> Any:
        ...

    def plot_dynamic_trajectory(
        self, neural_state: NeuralState, behavior_state: BehaviorState, **kwargs
    ) -> Any:
        ...

    def plot_atlas(self, atlas: NeuralBehaviorAtlas, **kwargs) -> Any:
        ...

    def plot_ensemble_activity(self, ensemble: EnsembleActivity, **kwargs) -> Any:
        ...
