#pragma once

#include "k_means.h"

#include <string>
#include <utility>
#include <vector>

struct InvertedList {
    std::vector<int> ids;
    std::vector<float> vectors; // Flattened (count * dimension)
};

enum class ClusteringMode {
    KMeans,
    HierarchicalKMeans,
    Balanced
};

struct ClusteringOptions {
    ClusteringMode mode = ClusteringMode::KMeans;
    int branching_factor = 32;
    float max_imbalance = 0.1f;
};

class IVFIndex {
public:
    IVFIndex(int dimension, int n_clusters, std::string metric = "l2");

    void Train(const std::vector<float> &vectors,
               int n_samples,
               const ClusteringOptions &options = ClusteringOptions{});
    void Add(const std::vector<float> &vectors, int n_vectors,
             const std::vector<int> *ids = nullptr);
    std::pair<std::vector<float>, std::vector<int>> Search(const std::vector<float> &query,
                                                           int k,
                                                           int n_probe = 1) const;

private:
    int dimension_;
    int n_clusters_;
    std::string metric_;
    KMeansQuantizer quantizer_;
    std::vector<InvertedList> inverted_lists_;
    bool is_trained_;
};
