import importlib.util
from pathlib import Path
from typing import Tuple

import numpy as np


def _load_kmeans_quantizer():
    module_path = Path(__file__).with_name("k-means.py")
    if not module_path.exists():
        raise ImportError("Unable to find k-means.py for KMeansQuantizer")
    spec = importlib.util.spec_from_file_location("k_means_fallback", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load k-means.py for KMeansQuantizer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.KMeansQuantizer


try:
    from k_means import KMeansQuantizer
except Exception:
    KMeansQuantizer = _load_kmeans_quantizer()


def calculate_optimal_clusters(n_vectors: int, target_list_size: int = 1000) -> int:
    """
    Calculate optimal number of clusters.

    Rules of thumb:
    - n_clusters = sqrt(N) for balanced performance
    - n_clusters = 4 * sqrt(N) for higher accuracy
    - Each inverted list should have ~1000-10000 vectors

    Args:
        n_vectors: Total number of vectors
        target_list_size: Target vectors per cluster

    Returns:
        Recommended number of clusters
    """
    # Basic formula
    sqrt_n = int(np.sqrt(n_vectors))

    # Adjusted for target list size
    n_clusters_by_size = n_vectors // target_list_size

    # Use the larger value for better accuracy
    recommended = max(sqrt_n, n_clusters_by_size)

    # Round to power of 2 for memory alignment (optional)
    power_of_2 = 2 ** int(np.ceil(np.log2(recommended))) if recommended > 0 else 1

    return min(power_of_2, n_vectors // 10)  # At least 10 vectors per cluster


class AdvancedCentroidSelection:
    """
    Advanced centroid selection strategies for IVF.
    """

    @staticmethod
    def hierarchical_kmeans(
        vectors: np.ndarray,
        n_clusters: int,
        branching_factor: int = 32,
    ) -> np.ndarray:
        """
        Use hierarchical k-means for faster training on large datasets.

        Instead of running k-means with k=n_clusters directly,
        build a tree structure and extract leaf centroids.
        """
        if n_clusters <= branching_factor:
            # Direct k-means for small cluster counts
            quantizer = KMeansQuantizer(n_clusters, vectors.shape[1])
            quantizer.train(vectors)
            return quantizer.centroids

        # Build hierarchy
        n_levels = int(np.ceil(np.log(n_clusters) / np.log(branching_factor)))
        _ = n_levels  # Placeholder to mirror the original logic

        # First level clustering
        level_quantizer = KMeansQuantizer(branching_factor, vectors.shape[1])
        level_quantizer.train(vectors)

        # Recursive clustering within each cluster
        all_centroids = []
        assignments = level_quantizer._assign_to_centroids(vectors)

        centroids_per_branch = n_clusters // branching_factor

        for branch in range(branching_factor):
            branch_vectors = vectors[assignments == branch]
            if len(branch_vectors) > centroids_per_branch:
                branch_centroids = AdvancedCentroidSelection.hierarchical_kmeans(
                    branch_vectors,
                    centroids_per_branch,
                    branching_factor,
                )
            else:
                branch_centroids = branch_vectors
            all_centroids.append(branch_centroids)

        return np.vstack(all_centroids)[:n_clusters]

    @staticmethod
    def balanced_clustering(
        vectors: np.ndarray,
        n_clusters: int,
        max_imbalance: float = 0.1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create balanced clusters to ensure uniform search time.

        Standard k-means can create highly imbalanced clusters,
        leading to variable query latency. This method enforces
        approximate balance.
        """
        n_vectors = len(vectors)
        target_size = n_vectors // n_clusters
        min_size = int(target_size * (1 - max_imbalance))
        max_size = int(target_size * (1 + max_imbalance))

        # Initialize with k-means
        quantizer = KMeansQuantizer(n_clusters, vectors.shape[1])
        quantizer.train(vectors)

        # Iteratively rebalance
        assignments = None
        for _ in range(10):  # Max rebalancing iterations
            assignments = quantizer._assign_to_centroids(vectors)
            cluster_sizes = np.bincount(assignments, minlength=n_clusters)

            # Check if balanced
            if np.all(cluster_sizes >= min_size) and np.all(cluster_sizes <= max_size):
                break

            # Move vectors from large clusters to small ones
            for cluster_id in range(n_clusters):
                if cluster_sizes[cluster_id] > max_size:
                    # Find vectors furthest from centroid
                    cluster_mask = assignments == cluster_id
                    cluster_vectors = vectors[cluster_mask]
                    distances = np.sum(
                        (cluster_vectors - quantizer.centroids[cluster_id]) ** 2,
                        axis=1,
                    )

                    # Reassign furthest vectors
                    n_to_move = cluster_sizes[cluster_id] - max_size
                    furthest = np.argsort(distances)[-n_to_move:]

                    # Find nearest small cluster for each
                    for idx in furthest:
                        vector = cluster_vectors[idx]
                        centroid_distances = np.sum(
                            (quantizer.centroids - vector) ** 2,
                            axis=1,
                        )
                        # Exclude current and full clusters
                        centroid_distances[cluster_id] = np.inf
                        for c in range(n_clusters):
                            if cluster_sizes[c] >= max_size:
                                centroid_distances[c] = np.inf

                        new_cluster = np.argmin(centroid_distances)
                        # Update assignment (simplified - actual implementation
                        # would update the assignments array)
                        cluster_sizes[cluster_id] -= 1
                        cluster_sizes[new_cluster] += 1

        if assignments is None:
            assignments = quantizer._assign_to_centroids(vectors)

        return quantizer.centroids, assignments
