#pragma once

#include <vector>

// Read-only index over a fixed set of centroids.  The centroids themselves
// are produced by BalancedKMeans (see balanced_kmeans.h); this class only
// offers the query-time "find n_probe nearest centroids" lookup.
class CentroidIndex {
public:
    CentroidIndex(int n_clusters, int dimension);

    void SetCentroids(const std::vector<float>& centroids);
    std::vector<int> Search(const std::vector<float>& query, int n_probe) const;

    const std::vector<float>& centroids() const { return centroids_; }
    int n_clusters() const { return n_clusters_; }
    int dimension() const { return dimension_; }

private:
    int n_clusters_;
    int dimension_;
    std::vector<float> centroids_;
};
