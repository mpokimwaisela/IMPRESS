#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct BalancedKMeansOptions {
    // Hard-balance slack: max_cluster_size = ceil((1 + eps) * n_samples / n_clusters)
    float eps = 0.05f;

    // Vanilla-kmeans warmup rounds run before the penalty-based BKM+ phase.
    int init_rounds = 20;

    // BKM+ outer rounds. Each round does num_subrounds mini-batch updates.
    int max_rounds = 150;
    int num_subrounds = 1000;

    // If n_samples > max_train_points, BKM+ runs on a random subsample
    // of size max_train_points; the full dataset is then assigned to the
    // resulting centroids and a greedy rebalance fixes overloaded clusters.
    // Negative -> 256 * n_clusters (FAISS-style).
    int max_train_points = -1;

    int64_t seed = 42;

    bool verbose = false;
};

struct BalancedKMeansResult {
    std::vector<float> centroids;       // n_clusters * dimension
    std::vector<int>   assignments;     // n_samples; values in [0, n_clusters)
    std::size_t        max_cluster_size = 0;
};

// Port of gp-ann's BalancedKMeans (penalty-driven BKM+ with vanilla-kmeans
// warmup and a final greedy rebalance), parallelised with OpenMP.
BalancedKMeansResult BalancedKMeans(const std::vector<float>& points,
                                    int n_samples,
                                    int dimension,
                                    int n_clusters,
                                    const BalancedKMeansOptions& opts = {});

// sqrt(n_samples) rounded DOWN to the previous power of two.
// Example: n_samples = 8'841'823 -> sqrt ~= 2973.52 -> 2048.
// Returns >= 1 for any n_samples >= 1.
int SqrtPow2Clusters(int n_samples);
