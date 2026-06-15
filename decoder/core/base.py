"""Abstract base classes for the decoder framework."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseDecoder(ABC):
    """Abstract decoder pipeline."""

    @abstractmethod
    def fit(self, neural_data: Any, behavior_data: Any) -> "BaseDecoder":
        """Fit the decoder pipeline to neural and behavioral data."""

    @abstractmethod
    def transform(self, neural_data: Any, behavior_data: Any) -> Any:
        """Transform data through the full decoder pipeline."""

    @abstractmethod
    def fit_transform(self, neural_data: Any, behavior_data: Any) -> Any:
        """Fit and transform in one step."""


class BaseModel(ABC):
    """Abstract ML model component."""

    @abstractmethod
    def fit(self, X: Any, y: Optional[Any] = None) -> "BaseModel":
        """Fit the model."""

    @abstractmethod
    def transform(self, X: Any) -> Any:
        """Transform data."""

    def fit_transform(self, X: Any, y: Optional[Any] = None) -> Any:
        """Fit and transform."""
        self.fit(X, y)
        return self.transform(X)


class BaseStatistic(ABC):
    """Abstract statistical test."""

    @abstractmethod
    def compute(self, *args, **kwargs) -> Any:
        """Compute the statistic."""

    @abstractmethod
    def summarize(self) -> Dict[str, Any]:
        """Return summary of results."""


class BaseVisualizer(ABC):
    """Abstract visualizer."""

    @abstractmethod
    def plot(self, *args, **kwargs) -> Any:
        """Generate a plot."""
