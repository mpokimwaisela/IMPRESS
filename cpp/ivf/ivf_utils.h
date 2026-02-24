#pragma once

#include "k_means.h"

#include <utility>
#include <vector>

int CalculateOptimalClusters(int n_vectors, int target_list_size = 1000);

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
};
