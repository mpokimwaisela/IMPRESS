#include "centroid_index.h"

#include "search_utils.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>

CentroidIndex::CentroidIndex(int n_clusters, int dimension)
    : n_clusters_(n_clusters), dimension_(dimension) {
    if (n_clusters_ <= 0) throw std::invalid_argument("n_clusters must be positive");
    if (dimension_ <= 0) throw std::invalid_argument("dimension must be positive");
}

void CentroidIndex::SetCentroids(const std::vector<float>& centroids) {
    if (centroids.size() !=
        static_cast<std::size_t>(n_clusters_) * dimension_) {
        throw std::invalid_argument("centroids size must be n_clusters * dimension");
    }
    centroids_ = centroids;
}

std::vector<int> CentroidIndex::Search(const std::vector<float>& query,
                                       int n_probe) const {
    if (query.size() != static_cast<std::size_t>(dimension_)) {
        throw std::invalid_argument("query must match dimension");
    }
    if (centroids_.empty() || n_probe <= 0) return {};

    if (n_probe > n_clusters_) n_probe = n_clusters_;

    std::vector<std::pair<float, int>> distances;
    distances.reserve(static_cast<std::size_t>(n_clusters_));
    for (int c = 0; c < n_clusters_; ++c) {
        const float* centroid =
            centroids_.data() + static_cast<std::size_t>(c) * dimension_;
        const float dist = ComputeL2Sqr(query.data(), centroid, dimension_);
        distances.emplace_back(dist, c);
    }

    auto cmp = [](const std::pair<float, int>& a,
                  const std::pair<float, int>& b) { return a.first < b.first; };

    if (n_probe < n_clusters_) {
        std::nth_element(distances.begin(), distances.begin() + n_probe,
                         distances.end(), cmp);
        std::sort(distances.begin(), distances.begin() + n_probe, cmp);
    } else {
        std::sort(distances.begin(), distances.end(), cmp);
    }

    std::vector<int> indices;
    indices.reserve(static_cast<std::size_t>(n_probe));
    for (int i = 0; i < n_probe; ++i) indices.push_back(distances[i].second);
    return indices;
}
