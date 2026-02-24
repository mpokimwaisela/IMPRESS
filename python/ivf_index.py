from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ivf_utils import AdvancedCentroidSelection, KMeansQuantizer

@dataclass
class InvertedList:
    """Storage for vectors in a single cluster."""
    ids: List[int]           # Original vector IDs
    vectors: np.ndarray      # Vector data (optional, for flat storage)
    codes: np.ndarray        # Compressed codes (for PQ storage)

class IVFIndex:
    """
    Inverted File Index for approximate nearest neighbor search.
    """

    def __init__(
        self,
        dimension: int,
        n_clusters: int,
        metric: str = "l2"
    ):
        """
        Initialize IVF index.

        Args:
            dimension: Vector dimension
            n_clusters: Number of clusters for coarse quantizer
            metric: Distance metric ('l2' or 'ip' for inner product)
        """
        self.dimension = dimension
        self.n_clusters = n_clusters
        self.metric = metric

        self.quantizer = KMeansQuantizer(n_clusters, dimension)
        self.inverted_lists = [
            {"ids": [], "vectors": []}
            for _ in range(n_clusters)
        ]
        self.is_trained = False

    def train(
        self,
        vectors: np.ndarray,
        method: str = "kmeans",
        branching_factor: int = 32,
        max_imbalance: float = 0.1,
    ) -> None:
        """
        Train the coarse quantizer on sample vectors.

        Args:
            vectors: Training vectors (can be a subset of full dataset)
            method: "kmeans", "hierarchical", or "balanced"
            branching_factor: Branching factor for hierarchical k-means
            max_imbalance: Allowed imbalance for balanced clustering
        """
        print(f"Training coarse quantizer with {len(vectors)} vectors...")
        method_key = method.lower()
        if method_key in ("kmeans", "lloyd"):
            self.quantizer.train(vectors)
        elif method_key in ("hierarchical", "hierarchical_kmeans"):
            centroids = AdvancedCentroidSelection.hierarchical_kmeans(
                vectors, self.n_clusters, branching_factor
            )
            self.quantizer.centroids = centroids
        elif method_key in ("balanced", "balanced_clustering"):
            centroids, _ = AdvancedCentroidSelection.balanced_clustering(
                vectors, self.n_clusters, max_imbalance
            )
            self.quantizer.centroids = centroids
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        self.is_trained = True
        print(f"Training complete. Created {self.n_clusters} clusters.")

    def add(self, vectors: np.ndarray, ids: np.ndarray = None) -> None:
        """
        Add vectors to the index.

        Args:
            vectors: Vectors to add, shape (n_vectors, dimension)
            ids: Optional vector IDs (defaults to sequential)
        """
        if not self.is_trained:
            raise RuntimeError("Index must be trained before adding vectors")

        if ids is None:
            ids = np.arange(len(vectors))

        # Assign vectors to clusters
        assignments = self.quantizer._assign_to_centroids(vectors)

        # Add to inverted lists
        for i, (vector, vector_id, cluster_id) in enumerate(
            zip(vectors, ids, assignments)
        ):
            self.inverted_lists[cluster_id]["ids"].append(vector_id)
            self.inverted_lists[cluster_id]["vectors"].append(vector)

        # Convert lists to arrays for efficiency
        for cluster_id in range(self.n_clusters):
            if self.inverted_lists[cluster_id]["vectors"]:
                self.inverted_lists[cluster_id]["vectors"] = np.array(
                    self.inverted_lists[cluster_id]["vectors"]
                )
    


    def search(self, query: np.ndarray, k: int, n_probe: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for k nearest neighbors.

        Args:
            query: Query vector, shape (dimension,)
            k: Number of nearest neighbors to return
            n_probe: Number of clusters to search (higher = more accurate but slower)

        Returns:
            Tuple of (distances, ids) for k nearest neighbors
        """
        # Find nearest clusters
        cluster_ids = self.quantizer.search(query, n_probe)

        # Collect candidates from probed clusters
        candidates = []
        candidate_ids = []

        for cluster_id in cluster_ids:
            inv_list = self.inverted_lists[cluster_id]
            if len(inv_list["ids"]) > 0:
                candidates.append(inv_list["vectors"])
                candidate_ids.extend(inv_list["ids"])

        if not candidates:
            return np.array([]), np.array([])

        # Concatenate all candidates
        candidates = np.vstack(candidates)
        candidate_ids = np.array(candidate_ids)

        # Compute exact distances for candidates
        if self.metric == "l2":
            distances = np.sum((candidates - query) ** 2, axis=1)
        else:  # inner product
            distances = -np.dot(candidates, query)

        # Get top-k
        top_k_indices = np.argsort(distances)[:k]

        return distances[top_k_indices], candidate_ids[top_k_indices]
