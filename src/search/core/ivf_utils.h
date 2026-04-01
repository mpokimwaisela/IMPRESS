#pragma once

#include "k_means.h"

#include <utility>
#include <vector>

int CalculateOptimalClusters(int n_vectors, int target_list_size = 1000);
int CalculateEncryptedOptimalClusters(int n_vectors, int dimension,
                                      int target_list_size = 1000,
                                      int max_plaintext_width = 32768);

class AdvancedCentroidSelection {
public:
    static std::vector<float> HierarchicalKMeans(const std::vector<float> &vectors,
                                                 int n_samples,
                                                 int dimension,
                                                 int n_clusters,
                                                 int branching_factor = 32);

    static std::pair<std::vector<float>, std::vector<int>> BalancedClustering(
        const std::vector<float> &vectors,
        int n_samples,
        int dimension,
        int n_clusters,
        float max_imbalance = 0.1f);

    static std::pair<std::vector<float>, std::vector<int>> RebalanceClustering(
        const std::vector<float> &vectors,
        int n_samples,
        int dimension,
        const std::vector<float> &initial_centroids,
        const std::vector<int> &initial_assignments,
        float max_imbalance = 0.1f,
        int max_iters = 4);
};
