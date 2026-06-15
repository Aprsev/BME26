"""Pydantic configuration schema for the decoder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Union

from pydantic import BaseModel, Field, field_validator


class NeuralConfig(BaseModel):
    """Configuration for neural data processing."""

    dim: int = Field(20, ge=1, le=1000, description="Latent dimensionality")
    method: str = Field("pca", pattern="^(pca|umap|autoencoder)$")
    whiten: bool = True


class BehaviorConfig(BaseModel):
    """Configuration for behavior data processing."""

    dim: int = Field(10, ge=1, le=100, description="Latent dimensionality")
    method: str = Field("pca", pattern="^(pca|umap)$")
    cluster: bool = True
    n_clusters: int = Field(10, ge=2, le=100)


class EnsembleConfig(BaseModel):
    """Configuration for neural ensemble discovery."""

    method: str = Field("nmf", pattern="^(nmf|sparse_pca)$")
    n_ensembles: int = Field(10, ge=2, le=500)
    alpha: float = Field(0.01, ge=0.0, le=10.0)


class AlignmentConfig(BaseModel):
    """Configuration for cross-modal alignment."""

    method: str = Field("cca", pattern="^(cca|correlation)$")
    n_components: int = Field(5, ge=1, le=50)


class DynamicConfig(BaseModel):
    """Configuration for dynamic analysis."""

    window_size: int = Field(100, ge=10, le=10000)
    step_size: int = Field(20, ge=1, le=1000)
    correlation_method: str = Field("pearson", pattern="^(pearson|spearman|kendall)$")


class StatisticsConfig(BaseModel):
    """Configuration for statistical validation."""

    n_permutations: int = Field(1000, ge=100, le=100000)
    alpha: float = Field(0.05, ge=0.001, le=0.5)
    fdr_method: str = Field("benjamini_hochberg", pattern="^(benjamini_hochberg|benjamini_yekutieli|bonferroni)$")
    bootstrap_n: int = Field(500, ge=50, le=10000)
    bootstrap_ci: float = Field(0.95, ge=0.5, le=0.999)


class VisualizationConfig(BaseModel):
    """Configuration for visualization."""

    style: str = "seaborn-v0_8-whitegrid"
    figsize: tuple = (12, 8)
    dpi: int = 150
    palette: str = "viridis"
    output_dir: str = "figures"


class DecoderSettings(BaseModel):
    """Master configuration for the decoder pipeline."""

    neural: NeuralConfig = NeuralConfig()
    behavior: BehaviorConfig = BehaviorConfig()
    ensemble: EnsembleConfig = EnsembleConfig()
    alignment: AlignmentConfig = AlignmentConfig()
    dynamic: DynamicConfig = DynamicConfig()
    statistics: StatisticsConfig = StatisticsConfig()
    visualization: VisualizationConfig = VisualizationConfig()
    random_state: int = Field(42, ge=0)

    @field_validator("random_state")
    @classmethod
    def validate_seed(cls, v: int) -> int:
        if v < 0:
            raise ValueError("random_state must be non-negative")
        return v

    def to_decoder_config(self):
        """Convert to the dataclass-based DecoderConfig."""
        from decoder.core.interfaces import DecoderConfig

        return DecoderConfig(
            neural_dim=self.neural.dim,
            neural_method=self.neural.method,
            neural_whiten=self.neural.whiten,
            behavior_dim=self.behavior.dim,
            behavior_method=self.behavior.method,
            behavior_cluster=self.behavior.cluster,
            behavior_n_clusters=self.behavior.n_clusters,
            ensemble_method=self.ensemble.method,
            n_ensembles=self.ensemble.n_ensembles,
            ensemble_alpha=self.ensemble.alpha,
            alignment_method=self.alignment.method,
            alignment_n_components=self.alignment.n_components,
            window_size=self.dynamic.window_size,
            step_size=self.dynamic.step_size,
            correlation_method=self.dynamic.correlation_method,
            n_permutations=self.statistics.n_permutations,
            alpha=self.statistics.alpha,
            fdr_method=self.statistics.fdr_method,
            bootstrap_n=self.statistics.bootstrap_n,
            bootstrap_ci=self.statistics.bootstrap_ci,
            random_state=self.random_state,
        )


def load_config(path: Union[str, Path]) -> DecoderSettings:
    """Load configuration from JSON file."""
    path = Path(path)
    with open(path, "r") as f:
        data = json.load(f)
    return DecoderSettings(**data)


def save_config(config: DecoderSettings, path: Union[str, Path]):
    """Save configuration to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(config.model_dump_json(indent=2))
