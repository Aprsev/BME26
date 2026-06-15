"""Neural-Behavior Atlas generator.

Computes direct ensemble-behavior correlations to build
the bipartite association graph.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import networkx as nx
import numpy as np
from numpy.typing import NDArray
from scipy.stats import pearsonr
from sklearn.decomposition import PCA

from decoder.core.interfaces import (
    AssociationMatrix,
    EnsembleActivity,
    NeuralBehaviorAtlas,
)

logger = logging.getLogger(__name__)


class NetworkAtlasGenerator:
    """Generate the Neural-Behavior Atlas as a weighted bipartite graph.

    Nodes: neural ensembles (left) and behavior states (right)
    Edges: significant associations with strength weights

    The atlas computes direct ensemble-behavior correlations rather than
    relying on the neural latent → behavior latent association matrix,
    which may have different dimensionality.
    """

    def __init__(self, min_edge_weight: float = 0.05):
        self.min_edge_weight = min_edge_weight

    def generate(
        self,
        ensemble_activity: EnsembleActivity,
        association: AssociationMatrix,
        behavior_labels: List[str],
        behavior_embeddings: Optional[NDArray] = None,
        behavior_states: Optional[NDArray] = None,
    ) -> NeuralBehaviorAtlas:
        """Generate the atlas from ensemble activity and association info.

        If behavior_embeddings or behavior_states are provided, computes
        direct ensemble-behavior correlations. Otherwise reduces the
        association matrix to match ensemble dimensionality.
        """
        logger.info("Generating Neural-Behavior Atlas...")

        ens_act = ensemble_activity.activity  # (T, n_ensembles)
        n_ensembles = ens_act.shape[1]
        n_behaviors = len(behavior_labels)

        ensemble_labels = [
            f"Ensemble_{i}" for i in range(n_ensembles)
        ]

        # ── Compute direct ensemble-behavior association ─────────
        if behavior_states is not None:
            # Discrete behavior states: compute state-triggered average
            # of ensemble activity for each behavior state
            assoc_matrix = np.zeros((n_ensembles, n_behaviors))
            for b in range(n_behaviors):
                mask = behavior_states == b
                if mask.sum() > 10:
                    assoc_matrix[:, b] = ens_act[mask].mean(axis=0)
                else:
                    assoc_matrix[:, b] = ens_act.mean(axis=0)

            # Normalize to z-scores
            assoc_matrix = (assoc_matrix - assoc_matrix.mean(axis=1, keepdims=True))
            std = assoc_matrix.std(axis=1, keepdims=True)
            std[std == 0] = 1
            assoc_matrix = assoc_matrix / std

            p_values = np.ones((n_ensembles, n_behaviors))
            significant_mask = np.abs(assoc_matrix) > 1.96  # ~p<0.05

        elif behavior_embeddings is not None:
            # Continuous embeddings: compute PCA then correlate
            pca = PCA(n_components=min(n_behaviors, behavior_embeddings.shape[1], 20))
            behav_latent = pca.fit_transform(behavior_embeddings)

            n_behav_dims = behav_latent.shape[1]
            assoc_matrix = np.zeros((n_ensembles, n_behav_dims))
            p_values = np.ones((n_ensembles, n_behav_dims))

            for i in range(n_ensembles):
                for j in range(n_behav_dims):
                    c, p = pearsonr(ens_act[:, i], behav_latent[:, j])
                    assoc_matrix[i, j] = c
                    p_values[i, j] = p

            significant_mask = p_values < 0.05
        else:
            # Fallback: reduce association matrix to match ensemble count
            assoc_matrix = association.matrix
            if assoc_matrix.shape[0] != n_ensembles:
                logger.info(
                    f"Association matrix dims ({assoc_matrix.shape}) don't match "
                    f"ensembles ({n_ensembles}). Reducing via SVD."
                )
                # Use SVD to project association matrix to ensemble dimensions
                try:
                    u, s, vh = np.linalg.svd(assoc_matrix, full_matrices=False)
                    assoc_matrix = u[:, :n_ensembles] @ np.diag(s[:n_ensembles]) @ vh[:n_ensembles, :]
                except Exception:
                    assoc_matrix = assoc_matrix[:n_ensembles, :]

            p_values = (
                association.p_values
                if association.p_values is not None and association.p_values.shape[0] == n_ensembles
                else np.ones_like(assoc_matrix)
            )
            significant_mask = (
                association.significant
                if association.significant is not None and association.significant.shape[0] == n_ensembles
                else np.abs(assoc_matrix) > 0.2
            )

        # Effect sizes (absolute correlation)
        effect_sizes = np.abs(assoc_matrix)

        # ── Build networkx graph ──────────────────────────────────
        G = nx.Graph()

        for i, label in enumerate(ensemble_labels):
            G.add_node(f"E:{label}", node_type="ensemble", index=i)

        for i, label in enumerate(behavior_labels):
            G.add_node(f"B:{label}", node_type="behavior", index=i)

        n_cols = assoc_matrix.shape[1]
        for i in range(n_ensembles):
            for j in range(min(n_cols, n_behaviors)):
                sig_val = significant_mask[i, j] if j < significant_mask.shape[1] else False
                assoc_val = assoc_matrix[i, j] if j < assoc_matrix.shape[1] else 0
                p_val = p_values[i, j] if j < p_values.shape[1] else 1.0

                if sig_val and abs(assoc_val) > self.min_edge_weight:
                    G.add_edge(
                        f"E:{ensemble_labels[i]}",
                        f"B:{behavior_labels[j]}",
                        weight=float(assoc_val),
                        p_value=float(p_val),
                        effect_size=float(abs(assoc_val)),
                    )

        logger.info(
            f"  Atlas: {n_ensembles} ensembles × {n_behaviors} behaviors, "
            f"{G.number_of_edges()} significant edges"
        )

        return NeuralBehaviorAtlas(
            ensemble_labels=ensemble_labels,
            behavior_labels=behavior_labels,
            association_matrix=assoc_matrix,
            p_values=p_values,
            significant_mask=significant_mask,
            effect_sizes=effect_sizes,
            graph=G,
            metadata={"n_ensembles": n_ensembles, "n_behaviors": n_behaviors},
        )
