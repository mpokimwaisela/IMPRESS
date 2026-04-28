#include "ivf_index.h"

#include "assignment.h"
#include "balanced_kmeans.h"
#include "inverted_list_builder.h"
#include "math_utils.h"

#include <algorithm>
#include <stdexcept>

IVFIndex::IVFIndex(int dimension, int n_clusters, std::string metric)
    : dimension_(dimension),
      n_clusters_(n_clusters),
      metric_(std::move(metric)),
      centroid_index_(n_clusters, dimension),
      inverted_lists_(static_cast<size_t>(n_clusters)),
      is_trained_(false)
{
    if (dimension_ <= 0) throw std::invalid_argument("dimension must be positive");
    if (n_clusters_ <= 0) throw std::invalid_argument("n_clusters must be positive");
    if (metric_ != "l2" && metric_ != "ip") {
        throw std::invalid_argument("metric must be 'l2' or 'ip'");
    }
}

void IVFIndex::Train(const std::vector<float>& vectors, int n_samples) {
    if (n_samples <= 0) throw std::invalid_argument("n_samples must be positive");
    if (vectors.size() != static_cast<size_t>(n_samples) * dimension_) {
        throw std::invalid_argument("vectors size must be n_samples * dimension");
    }

    BalancedKMeansResult result =
        BalancedKMeans(vectors, n_samples, dimension_, n_clusters_);
    centroid_index_.SetCentroids(result.centroids);
    is_trained_ = true;
}

void IVFIndex::Add(const std::vector<float>& vectors, int n_vectors,
                   const std::vector<int>* ids) {
    if (!is_trained_) {
        throw std::runtime_error("Index must be trained before adding vectors");
    }
    if (n_vectors <= 0) return;
    if (vectors.size() != static_cast<size_t>(n_vectors) * dimension_) {
        throw std::invalid_argument("vectors size must be n_vectors * dimension");
    }
    if (ids && ids->size() != static_cast<size_t>(n_vectors)) {
        throw std::invalid_argument("ids size must match n_vectors");
    }

    const std::vector<int> assignments =
        AssignVectorsToCentroids(vectors, n_vectors, dimension_,
                                 centroid_index_.centroids(), n_clusters_);
    AppendToInvertedLists(&inverted_lists_, dimension_, vectors, n_vectors,
                          assignments, ids);
}

std::pair<std::vector<float>, std::vector<int>> IVFIndex::Search(
    const std::vector<float>& query, int k, int n_probe) const {
    if (query.size() != static_cast<size_t>(dimension_)) {
        throw std::invalid_argument("query must match dimension");
    }
    if (k <= 0 || n_probe <= 0) {
        return {std::vector<float>{}, std::vector<int>{}};
    }

    const std::vector<int> cluster_ids = centroid_index_.Search(query, n_probe);
    std::vector<float> candidates;
    std::vector<int> candidate_ids;

    for (int cluster_id : cluster_ids) {
        const InvertedList& list = inverted_lists_[static_cast<size_t>(cluster_id)];
        if (!list.ids.empty()) {
            candidate_ids.insert(candidate_ids.end(), list.ids.begin(), list.ids.end());
            candidates.insert(candidates.end(), list.vectors.begin(), list.vectors.end());
        }
    }

    if (candidate_ids.empty()) {
        return {std::vector<float>{}, std::vector<int>{}};
    }

    const int candidate_count = static_cast<int>(candidate_ids.size());
    if (candidates.size() != static_cast<size_t>(candidate_count) * dimension_) {
        throw std::runtime_error("candidate buffer size mismatch");
    }

    std::vector<std::pair<float, int>> scored;
    scored.reserve(static_cast<size_t>(candidate_count));
    for (int i = 0; i < candidate_count; ++i) {
        const float* vi = candidates.data() + static_cast<size_t>(i) * dimension_;
        float dist = 0.0f;
        if (metric_ == "l2") {
            dist = ComputeL2Sqr(vi, query.data(), dimension_);
        } else {
            dist = -ComputeInnerProduct(vi, query.data(), dimension_);
        }
        scored.emplace_back(dist, candidate_ids[static_cast<size_t>(i)]);
    }

    const int k_use = std::min(k, candidate_count);
    auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
        return a.first < b.first;
    };
    if (k_use < candidate_count) {
        std::nth_element(scored.begin(), scored.begin() + k_use, scored.end(), cmp);
        std::sort(scored.begin(), scored.begin() + k_use, cmp);
    } else {
        std::sort(scored.begin(), scored.end(), cmp);
    }

    std::vector<float> distances;
    std::vector<int> ids;
    distances.reserve(static_cast<size_t>(k_use));
    ids.reserve(static_cast<size_t>(k_use));
    for (int i = 0; i < k_use; ++i) {
        distances.push_back(scored[static_cast<size_t>(i)].first);
        ids.push_back(scored[static_cast<size_t>(i)].second);
    }

    return {distances, ids};
}
