"""
Scientific visualization for the Neural-Behavior Association Decoder.

Produces publication-quality plots including:
- Neural manifold (PCA/UMAP trajectories)
- Behavior manifold
- Correlation heatmaps
- State transition graphs
- Dynamic trajectory plots
- Neural-Behavior Atlas
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import networkx as nx
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from numpy.typing import NDArray

from decoder.core.interfaces import (
    AssociationMatrix,
    BehaviorState,
    EnsembleActivity,
    NeuralBehaviorAtlas,
    NeuralState,
)

logger = logging.getLogger(__name__)

# Use non-interactive backend for headless environments
try:
    if os.environ.get("DISPLAY", "") == "" and os.name != "nt":
        matplotlib.use("Agg")
except Exception:
    pass


class DecoderVisualizer:
    """Publication-quality visualizations for neural-behavior decoding."""

    def __init__(
        self,
        style: str = "seaborn-v0_8-whitegrid",
        figsize: Tuple[float, float] = (12, 8),
        dpi: int = 150,
        palette: str = "viridis",
        output_dir: Optional[Union[str, Path]] = None,
    ):
        self.style = style
        self.figsize = figsize
        self.dpi = dpi
        self.palette = palette
        self.output_dir = Path(output_dir) if output_dir else Path.cwd() / "figures"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        plt.style.use(style)

    def _save_or_show(self, fig: Figure, filename: str, show: bool = True, dpi: Optional[int] = None):
        """Save figure and optionally display."""
        save_path = self.output_dir / filename
        fig.savefig(save_path, dpi=dpi or self.dpi, bbox_inches="tight", facecolor="white")
        logger.info(f"Saved figure: {save_path}")
        if show:
            plt.show()
        else:
            plt.close(fig)

    # ──────────────────────────────────────────────
    # 1. Neural Manifold
    # ──────────────────────────────────────────────

    def plot_neural_manifold(
        self,
        neural_state: NeuralState,
        color_by: Optional[NDArray] = None,
        color_label: str = "Value",
        show: bool = True,
        ax: Optional[Axes] = None,
    ) -> Figure:
        """Plot neural latent space trajectory (2D or 3D)."""
        latent = neural_state.latent
        n_dims = latent.shape[1]

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        else:
            fig = ax.figure

        if n_dims >= 2:
            if color_by is None:
                color_by = np.arange(latent.shape[0])

            scatter = ax.scatter(
                latent[:, 0],
                latent[:, 1],
                c=color_by,
                cmap=self.palette,
                s=10,
                alpha=0.7,
                edgecolors="none",
            )
            # Add trajectory lines
            ax.plot(latent[:, 0], latent[:, 1], "k-", alpha=0.3, linewidth=0.5)
            plt.colorbar(scatter, ax=ax, label=color_label)

        ax.set_xlabel(f"Latent Dim 1 ({neural_state.method})")
        ax.set_ylabel(f"Latent Dim 2 ({neural_state.method})")
        ax.set_title("Neural State Space Manifold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        self._save_or_show(fig, "neural_manifold.png", show=show)
        return fig

    # ──────────────────────────────────────────────
    # 2. Behavior Manifold
    # ──────────────────────────────────────────────

    def plot_behavior_manifold(
        self,
        behavior_state: BehaviorState,
        color_by: Optional[NDArray] = None,
        show: bool = True,
        ax: Optional[Axes] = None,
    ) -> Figure:
        """Plot behavior latent manifold."""
        latent = behavior_state.latent

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        else:
            fig = ax.figure

        if color_by is None and behavior_state.cluster_labels is not None:
            color_by = behavior_state.cluster_labels

        if color_by is not None:
            n_colors = len(np.unique(color_by))
            cmap = plt.cm.get_cmap("tab10", n_colors) if n_colors <= 10 else plt.cm.viridis
            scatter = ax.scatter(
                latent[:, 0],
                latent[:, 1],
                c=color_by,
                cmap=cmap,
                s=15,
                alpha=0.7,
                edgecolors="k",
                linewidth=0.3,
            )
            cbar = plt.colorbar(scatter, ax=ax, label="Behavior State")
        else:
            ax.scatter(latent[:, 0], latent[:, 1], s=10, alpha=0.6)

        ax.set_xlabel(f"Behavior Dim 1 ({behavior_state.method})")
        ax.set_ylabel(f"Behavior Dim 2 ({behavior_state.method})")
        ax.set_title("Behavior State Space Manifold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        self._save_or_show(fig, "behavior_manifold.png", show=show)
        return fig

    # ──────────────────────────────────────────────
    # 3. Association Heatmap
    # ──────────────────────────────────────────────

    def plot_association_heatmap(
        self,
        association: AssociationMatrix,
        show: bool = True,
        ax: Optional[Axes] = None,
        annotate: bool = False,
    ) -> Figure:
        """Plot neural-behavior association matrix as a heatmap."""
        matrix = association.matrix
        sig = association.significant

        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        else:
            fig = ax.figure

        # Plot heatmap
        vmax = max(abs(matrix.min()), abs(matrix.max()))
        im = ax.imshow(
            matrix,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            interpolation="nearest",
        )

        # Mark significant cells
        if sig is not None and np.any(sig):
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    if sig[i, j]:
                        ax.plot(j, i, "k*", markersize=8, markeredgecolor="w",
                                markeredgewidth=0.5)

        plt.colorbar(im, ax=ax, label="Association Strength (r)")

        # Labels
        x_labels = association.behavior_labels or [f"B{i}" for i in range(matrix.shape[1])]
        y_labels = association.neural_labels or [f"N{i}" for i in range(matrix.shape[0])]

        ax.set_xticks(range(len(x_labels)))
        ax.set_yticks(range(len(y_labels)))
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(y_labels, fontsize=8)

        ax.set_xlabel("Behavior Dimensions")
        ax.set_ylabel("Neural Dimensions")
        ax.set_title("Neural-Behavior Association Matrix")

        # Annotate values
        if annotate:
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                           fontsize=6, color="k" if abs(matrix[i, j]) < vmax * 0.6 else "w")

        self._save_or_show(fig, "association_heatmap.png", show=show)
        return fig

    # ──────────────────────────────────────────────
    # 4. Dynamic Trajectory
    # ──────────────────────────────────────────────

    def plot_dynamic_trajectory(
        self,
        neural_state: NeuralState,
        behavior_state: BehaviorState,
        neural_color: str = "#2196F3",
        behavior_color: str = "#FF5722",
        show: bool = True,
    ) -> Figure:
        """Plot dynamic neural and behavior trajectories over time."""
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

        T = neural_state.n_timepoints
        time = np.arange(T)

        # Top: Neural latent trajectory (first 3 dims)
        ax = axes[0]
        for d in range(min(3, neural_state.latent_dim)):
            ax.plot(time, neural_state.latent[:, d], label=f"Neural Dim {d+1}",
                   alpha=0.8, linewidth=0.8)
        ax.set_ylabel("Neural Latent Value")
        ax.set_title("Neural State Trajectory")
        ax.legend(loc="upper right", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Middle: Behavior latent trajectory (first 3 dims)
        ax = axes[1]
        for d in range(min(3, behavior_state.latent_dim)):
            ax.plot(time, behavior_state.latent[:, d], label=f"Behav Dim {d+1}",
                   alpha=0.8, linewidth=0.8)
        ax.set_ylabel("Behavior Latent Value")
        ax.set_title("Behavior State Trajectory")
        ax.legend(loc="upper right", fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Bottom: Neural-Behavior correlation over time via sliding window
        ax = axes[2]
        window = 50
        corr_over_time = []
        for t in range(window, T):
            corr = np.corrcoef(
                neural_state.latent[t - window : t, 0],
                behavior_state.latent[t - window : t, 0],
            )[0, 1]
            corr_over_time.append(corr)

        ax.plot(
            np.arange(window, T),
            corr_over_time,
            color="purple",
            linewidth=1.0,
        )
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Time (frames)")
        ax.set_ylabel("Correlation (r)")
        ax.set_title("Dynamic Neural-Behavior Association (Dim 1)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        self._save_or_show(fig, "dynamic_trajectory.png", show=show)
        return fig

    # ──────────────────────────────────────────────
    # 5. Ensemble Activity
    # ──────────────────────────────────────────────

    def plot_ensemble_activity(
        self,
        ensemble: EnsembleActivity,
        show: bool = True,
    ) -> Figure:
        """Plot neural ensemble temporal activity."""
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        activity = ensemble.activity  # (T, n_ensembles)
        T = activity.shape[0]
        time = np.arange(T)

        # Top: Ensemble activity raster
        ax = axes[0]
        im = ax.imshow(
            activity.T,
            aspect="auto",
            cmap="viridis",
            interpolation="nearest",
            extent=[0, T, 0, ensemble.n_ensembles],
        )
        plt.colorbar(im, ax=ax, label="Activation")
        ax.set_ylabel("Ensemble")
        ax.set_title("Neural Ensemble Activity Over Time")
        ax.set_yticks(np.arange(ensemble.n_ensembles) + 0.5)
        ax.set_yticklabels([f"E{i}" for i in range(ensemble.n_ensembles)])

        # Bottom: Total ensemble activity
        ax = axes[1]
        total_activity = activity.sum(axis=1)
        ax.fill_between(time, total_activity, alpha=0.3, color="steelblue")
        ax.plot(time, total_activity, "steelblue", linewidth=0.8)
        ax.set_xlabel("Time (frames)")
        ax.set_ylabel("Total Ensemble Activity")
        ax.set_title("Population Ensemble Dynamics")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        self._save_or_show(fig, "ensemble_activity.png", show=show)
        return fig

    # ──────────────────────────────────────────────
    # 6. Neural-Behavior Atlas (Network Graph)
    # ──────────────────────────────────────────────

    def plot_atlas(
        self,
        atlas: NeuralBehaviorAtlas,
        show: bool = True,
        layout: str = "bipartite",
    ) -> Figure:
        """Plot the Neural-Behavior Atlas as a bipartite network graph."""
        if atlas.graph is None or atlas.graph.number_of_nodes() == 0:
            logger.warning("Atlas graph is empty; cannot plot.")
            fig, ax = plt.subplots(figsize=self.figsize)
            ax.text(0.5, 0.5, "No significant associations found",
                   ha="center", va="center", fontsize=14)
            return fig

        fig, ax = plt.subplots(1, 1, figsize=self.figsize)

        G = atlas.graph

        # Separate nodes by type
        ensemble_nodes = [
            n for n, attr in G.nodes(data=True) if attr.get("node_type") == "ensemble"
        ]
        behavior_nodes = [
            n for n, attr in G.nodes(data=True) if attr.get("node_type") == "behavior"
        ]

        if layout == "bipartite":
            pos = nx.bipartite_layout(G, ensemble_nodes, align="horizontal")
        else:
            pos = nx.spring_layout(G, seed=42, k=0.5)

        # Edge weights for width
        edge_weights = [G[u][v].get("weight", 0.5) for u, v in G.edges()]
        edge_colors = [G[u][v].get("weight", 0) for u, v in G.edges()]

        # Draw
        nx.draw_networkx_nodes(
            G, pos, nodelist=ensemble_nodes, node_color="#4CAF50",
            node_size=600, label="Neural Ensembles", ax=ax, edgecolors="k", linewidths=1,
        )
        nx.draw_networkx_nodes(
            G, pos, nodelist=behavior_nodes, node_color="#FF9800",
            node_size=600, label="Behavior States", ax=ax, edgecolors="k", linewidths=1,
        )

        # Normalize edge widths
        if edge_weights:
            max_w = max(abs(w) for w in edge_weights)
            normalized_widths = [1 + 4 * abs(w) / max_w if max_w > 0 else 1 for w in edge_weights]
        else:
            normalized_widths = [1]

        # Edge colormap
        norm = mcolors.Normalize(vmin=min(edge_colors) if edge_colors else -1,
                                 vmax=max(edge_colors) if edge_colors else 1)
        cmap = plt.cm.RdBu_r

        for (u, v), w, width in zip(G.edges(), edge_colors, normalized_widths):
            nx.draw_networkx_edges(
                G, pos, edgelist=[(u, v)],
                width=width, edge_color=[cmap(norm(w))],
                alpha=0.7, ax=ax, arrows=False,
            )

        # Labels
        labels = {n: n.replace("E:", "").replace("B:", "") for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=9, ax=ax)

        # Colorbar for edges
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, label="Association Strength", shrink=0.8)
        cbar.ax.tick_params(labelsize=8)

        ax.set_title("Neural-Behavior Association Atlas", fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.axis("off")

        self._save_or_show(fig, "neural_behavior_atlas.png", show=show)
        return fig

    # ──────────────────────────────────────────────
    # 7. Comprehensive Dashboard
    # ──────────────────────────────────────────────

    def plot_dashboard(
        self,
        neural_state: NeuralState,
        behavior_state: BehaviorState,
        association: AssociationMatrix,
        ensemble: EnsembleActivity,
        atlas: NeuralBehaviorAtlas,
        show: bool = True,
    ) -> Figure:
        """Generate a comprehensive multi-panel dashboard figure."""
        fig = plt.figure(figsize=(20, 16))
        gs = GridSpec(3, 3, figure=fig)

        # Panel 1: Neural manifold
        ax1 = fig.add_subplot(gs[0, 0])
        self.plot_neural_manifold(neural_state, ax=ax1, show=False)
        ax1.set_title("Neural Manifold", fontsize=12)

        # Panel 2: Behavior manifold
        ax2 = fig.add_subplot(gs[0, 1])
        self.plot_behavior_manifold(behavior_state, ax=ax2, show=False)
        ax2.set_title("Behavior Manifold", fontsize=12)

        # Panel 3: Association heatmap
        ax3 = fig.add_subplot(gs[0, 2])
        self.plot_association_heatmap(association, ax=ax3, show=False)
        ax3.set_title("Association Matrix", fontsize=12)

        # Panel 4: Ensemble activity
        ax4 = fig.add_subplot(gs[1, :])
        self._plot_ensemble_raster(ensemble, ax=ax4)
        ax4.set_title("Ensemble Activity", fontsize=12)

        # Panel 5: Dynamic trajectory
        ax5 = fig.add_subplot(gs[2, 0])
        self._plot_correlation_trajectory(neural_state, behavior_state, ax=ax5)
        ax5.set_title("Dynamic Association", fontsize=12)

        # Panel 6: Atlas
        ax6 = fig.add_subplot(gs[2, 1:])
        if atlas.graph and atlas.graph.number_of_nodes() > 0:
            self._plot_atlas_on_ax(atlas, ax=ax6)
        ax6.set_title("Association Atlas", fontsize=12)

        plt.tight_layout()
        self._save_or_show(fig, "dashboard.png", show=show)
        return fig

    def _plot_ensemble_raster(self, ensemble: EnsembleActivity, ax: Axes):
        """Helper: ensemble raster."""
        activity = ensemble.activity.T
        im = ax.imshow(activity, aspect="auto", cmap="viridis", interpolation="nearest")
        ax.set_xlabel("Time")
        ax.set_ylabel("Ensemble")
        plt.colorbar(im, ax=ax, label="Activity")

    def _plot_correlation_trajectory(
        self, neural_state: NeuralState, behavior_state: BehaviorState, ax: Axes
    ):
        """Helper: dynamic correlation over time."""
        window = 50
        T = neural_state.n_timepoints
        corr_over_time = []
        for t in range(window, T):
            corr = np.corrcoef(
                neural_state.latent[t - window : t, 0],
                behavior_state.latent[t - window : t, 0],
            )[0, 1]
            corr_over_time.append(corr)
        ax.plot(np.arange(window, T), corr_over_time, "purple", linewidth=0.8)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
        ax.set_xlabel("Time")
        ax.set_ylabel("Correlation (r)")

    def _plot_atlas_on_ax(self, atlas: NeuralBehaviorAtlas, ax: Axes):
        """Helper: plot atlas on a given axes."""
        G = atlas.graph
        ensemble_nodes = [
            n for n, attr in G.nodes(data=True) if attr.get("node_type") == "ensemble"
        ]
        behavior_nodes = [
            n for n, attr in G.nodes(data=True) if attr.get("node_type") == "behavior"
        ]
        pos = nx.bipartite_layout(G, ensemble_nodes, align="horizontal")

        nx.draw_networkx_nodes(G, pos, nodelist=ensemble_nodes, node_color="#4CAF50",
                              node_size=300, ax=ax, edgecolors="k", linewidths=1)
        nx.draw_networkx_nodes(G, pos, nodelist=behavior_nodes, node_color="#FF9800",
                              node_size=300, ax=ax, edgecolors="k", linewidths=1)

        edge_weights = [G[u][v].get("weight", 0.5) for u, v in G.edges()]
        if edge_weights:
            normalized = [1 + 3 * abs(w) / max(abs(w) for w in edge_weights) for w in edge_weights]
            nx.draw_networkx_edges(G, pos, width=normalized, alpha=0.6, ax=ax,
                                  edge_color="gray")
        labels = {n: n.split(":")[1][:8] for n in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, ax=ax)
        ax.axis("off")
