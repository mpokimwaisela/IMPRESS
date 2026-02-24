import numpy as np
from typing import Tuple, List
# import faiss

class KMeansQuantizer:
    """
    Coarse quantizer using k-means clustering for IVF index.
    """

    def __init__(self, n_clusters: int, dimension: int, n_iter: int = 20):
        """
        Initialize the k-means quantizer.

        Args:
            n_clusters: Number of clusters (typically sqrt(N) to 4*sqrt(N))
            dimension: Vector dimension
            n_iter: Number of k-means iterations
        """
        self.n_clusters = n_clusters
        self.dimension = dimension
        self.n_iter = n_iter
        self.centroids = None

    def train(self, vectors: np.ndarray) -> None:
        """
        Train k-means on the vector dataset.

        Args:
            vectors: Training vectors of shape (n_samples, dimension)
        """
        # Ensure vectors are float32 for FAISS compatibility
        vectors = vectors.astype(np.float32)

        # Initialize centroids using k-means++
        self.centroids = self._kmeans_plusplus_init(vectors)

        # Run Lloyd's algorithm
        for iteration in range(self.n_iter):
            # Assign vectors to nearest centroids
            assignments = self._assign_to_centroids(vectors)

            # Update centroids
            new_centroids = np.zeros_like(self.centroids)
            counts = np.zeros(self.n_clusters)

            for i, cluster_id in enumerate(assignments):
                new_centroids[cluster_id] += vectors[i]
                counts[cluster_id] += 1

            # Handle empty clusters
            for k in range(self.n_clusters):
                if counts[k] > 0:
                    new_centroids[k] /= counts[k]
                else:
                    # Reinitialize empty cluster with random vector
                    new_centroids[k] = vectors[np.random.randint(len(vectors))]

            self.centroids = new_centroids

    def _kmeans_plusplus_init(self, vectors: np.ndarray) -> np.ndarray:
        """
        Initialize centroids using k-means++ algorithm.
        """
        n_samples = len(vectors)
        centroids = np.zeros((self.n_clusters, self.dimension), dtype=np.float32)

        # Choose first centroid randomly
        centroids[0] = vectors[np.random.randint(n_samples)]

        # Choose remaining centroids
        for k in range(1, self.n_clusters):
            # Compute distances to nearest centroid
            distances = np.min([
                np.sum((vectors - centroids[j]) ** 2, axis=1)
                for j in range(k)
            ], axis=0)

            # Sample proportional to squared distance
            probabilities = distances / distances.sum()
            centroids[k] = vectors[np.random.choice(n_samples, p=probabilities)]

        return centroids

    def _assign_to_centroids(self, vectors: np.ndarray) -> np.ndarray:
        """
        Assign each vector to its nearest centroid.
        """
        # Compute distances using broadcasting
        distances = np.sum(
            (vectors[:, np.newaxis] - self.centroids) ** 2,
            axis=2
        )
        return np.argmin(distances, axis=1)

    def search(self, query: np.ndarray, n_probe: int) -> np.ndarray:
        """
        Find the n_probe nearest centroids for a query vector.

        Args:
            query: Query vector of shape (dimension,)
            n_probe: Number of clusters to probe

        Returns:
            Indices of nearest centroids
        """
        distances = np.sum((self.centroids - query) ** 2, axis=1)
        return np.argsort(distances)[:n_probe]