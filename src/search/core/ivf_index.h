#pragma once

#include "centroid_index.h"
#include "ivf_types.h"

#include <string>
#include <utility>
#include <vector>

class IVFIndex {
public:
    IVFIndex(int dimension, int n_clusters, std::string metric = "l2");

    // Train centroids on the provided vectors using BalancedKMeans.
    // n_clusters is taken from the constructor; callers that want the
    // sqrt(N) -> previous-power-of-2 heuristic should pass
    // SqrtPow2Clusters(n_samples) when constructing the index.
    void Train(const std::vector<float>& vectors, int n_samples);

    void Add(const std::vector<float>& vectors, int n_vectors,
             const std::vector<int>* ids = nullptr);

    std::pair<std::vector<float>, std::vector<int>> Search(
        const std::vector<float>& query, int k, int n_probe = 1) const;

private:
    int dimension_;
    int n_clusters_;
    std::string metric_;
    CentroidIndex centroid_index_;
    std::vector<InvertedList> inverted_lists_;
    bool is_trained_;
};
