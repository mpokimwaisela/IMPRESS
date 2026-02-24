#include "ivf_index.h"
#include "ivf_utils.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

float L2Sqr(const float *a, const float *b, int d)
{
    float s = 0.0f;
    for (int i = 0; i < d; ++i) {
        float t = a[i] - b[i];
        s += t * t;
    }
    return s;
}

float Dot(const float *a, const float *b, int d)
{
    float s = 0.0f;
    for (int i = 0; i < d; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

} // namespace

IVFIndex::IVFIndex(int dimension, int n_clusters, std::string metric)
    : dimension_(dimension),
      n_clusters_(n_clusters),
      metric_(std::move(metric)),
      quantizer_(n_clusters, dimension),
      inverted_lists_(static_cast<size_t>(n_clusters)),
      is_trained_(false)
{
    if (dimension_ <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (n_clusters_ <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }
    if (metric_ != "l2" && metric_ != "ip") {
        throw std::invalid_argument("metric must be 'l2' or 'ip'");
    }
}

void IVFIndex::Train(const std::vector<float> &vectors,
                     int n_samples,
                     const ClusteringOptions &options)
{
    if (n_samples <= 0) {
        throw std::invalid_argument("n_samples must be positive");
    }
    if (vectors.size() != static_cast<size_t>(n_samples) * dimension_) {
        throw std::invalid_argument("vectors size must be n_samples * dimension");
    }

    switch (options.mode) {
    case ClusteringMode::KMeans:
        quantizer_.Train(vectors, n_samples);
        break;
    case ClusteringMode::HierarchicalKMeans: {
        std::vector<float> centroids =
            AdvancedCentroidSelection::HierarchicalKMeans(
                vectors, n_samples, dimension_, n_clusters_, options.branching_factor);
        quantizer_.SetCentroids(centroids);
        break;
    }
    case ClusteringMode::Balanced: {
        auto result = AdvancedCentroidSelection::BalancedClustering(
            vectors, n_samples, dimension_, n_clusters_, options.max_imbalance);
        quantizer_.SetCentroids(result.first);
        break;
    }
    default:
        throw std::invalid_argument("Unknown clustering mode");
    }

    is_trained_ = true;
}

void IVFIndex::Add(const std::vector<float> &vectors, int n_vectors,
                   const std::vector<int> *ids)
{
    if (!is_trained_) {
        throw std::runtime_error("Index must be trained before adding vectors");
    }
    if (n_vectors <= 0) {
        return;
    }
    if (vectors.size() != static_cast<size_t>(n_vectors) * dimension_) {
        throw std::invalid_argument("vectors size must be n_vectors * dimension");
    }
    if (ids && ids->size() != static_cast<size_t>(n_vectors)) {
        throw std::invalid_argument("ids size must match n_vectors");
    }

    std::vector<int> assignments(static_cast<size_t>(n_vectors));
    const auto &centroids = quantizer_.centroids();

    #pragma omp parallel for
    for (int i = 0; i < n_vectors; ++i) {
        const float *xi = vectors.data() + static_cast<size_t>(i) * dimension_;
        float best = std::numeric_limits<float>::max();
        int best_c = 0;
        for (int c = 0; c < n_clusters_; ++c) {
            const float *centroid =
                centroids.data() + static_cast<size_t>(c) * dimension_;
            float dist = L2Sqr(xi, centroid, dimension_);
            if (dist < best) {
                best = dist;
                best_c = c;
            }
        }
        assignments[static_cast<size_t>(i)] = best_c;
    }

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif
    std::vector<std::vector<int>> local_counts(
        static_cast<size_t>(num_threads),
        std::vector<int>(static_cast<size_t>(n_clusters_), 0));

    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto &local = local_counts[static_cast<size_t>(tid)];

        #pragma omp for
        for (int i = 0; i < n_vectors; ++i) {
            int c = assignments[static_cast<size_t>(i)];
            local[static_cast<size_t>(c)]++;
        }
    }

    std::vector<int> counts(static_cast<size_t>(n_clusters_), 0);
    for (int t = 0; t < num_threads; ++t) {
        const auto &local = local_counts[static_cast<size_t>(t)];
        for (int c = 0; c < n_clusters_; ++c) {
            counts[static_cast<size_t>(c)] += local[static_cast<size_t>(c)];
        }
    }

    std::vector<size_t> base_ids(static_cast<size_t>(n_clusters_), 0);
    std::vector<size_t> base_vecs(static_cast<size_t>(n_clusters_), 0);
    for (int c = 0; c < n_clusters_; ++c) {
        InvertedList &list = inverted_lists_[static_cast<size_t>(c)];
        base_ids[static_cast<size_t>(c)] = list.ids.size();
        base_vecs[static_cast<size_t>(c)] = list.vectors.size();
        if (counts[static_cast<size_t>(c)] > 0) {
            list.ids.resize(base_ids[static_cast<size_t>(c)] +
                            static_cast<size_t>(counts[static_cast<size_t>(c)]));
            list.vectors.resize(base_vecs[static_cast<size_t>(c)] +
                                static_cast<size_t>(counts[static_cast<size_t>(c)]) *
                                    dimension_);
        }
    }

    std::vector<int> write_offsets(static_cast<size_t>(n_clusters_), 0);

    #pragma omp parallel for
    for (int i = 0; i < n_vectors; ++i) {
        int cluster_id = assignments[static_cast<size_t>(i)];
        int offset = 0;
        #pragma omp atomic capture
        offset = write_offsets[static_cast<size_t>(cluster_id)]++;

        InvertedList &list = inverted_lists_[static_cast<size_t>(cluster_id)];
        int vector_id = ids ? (*ids)[static_cast<size_t>(i)] : i;
        size_t id_pos = base_ids[static_cast<size_t>(cluster_id)] +
                        static_cast<size_t>(offset);
        list.ids[id_pos] = vector_id;

        const float *xi = vectors.data() + static_cast<size_t>(i) * dimension_;
        size_t vec_pos = base_vecs[static_cast<size_t>(cluster_id)] +
                         static_cast<size_t>(offset) * dimension_;
        float *dst = list.vectors.data() + vec_pos;
        for (int j = 0; j < dimension_; ++j) {
            dst[j] = xi[j];
        }
    }
}

std::pair<std::vector<float>, std::vector<int>> IVFIndex::Search(
    const std::vector<float> &query,
    int k,
    int n_probe) const
{
    if (query.size() != static_cast<size_t>(dimension_)) {
        throw std::invalid_argument("query must match dimension");
    }
    if (k <= 0 || n_probe <= 0) {
        return {std::vector<float>{}, std::vector<int>{}};
    }

    std::vector<int> cluster_ids = quantizer_.Search(query, n_probe);
    std::vector<float> candidates;
    std::vector<int> candidate_ids;

    for (int cluster_id : cluster_ids) {
        const InvertedList &list = inverted_lists_[static_cast<size_t>(cluster_id)];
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
        const float *vi = candidates.data() + static_cast<size_t>(i) * dimension_;
        float dist = 0.0f;
        if (metric_ == "l2") {
            dist = L2Sqr(vi, query.data(), dimension_);
        } else {
            dist = -Dot(vi, query.data(), dimension_);
        }
        scored.emplace_back(dist, candidate_ids[static_cast<size_t>(i)]);
    }

    int k_use = std::min(k, candidate_count);
    auto nth = scored.begin() + k_use;
    if (k_use < candidate_count) {
        std::nth_element(scored.begin(), nth, scored.end(),
                         [](const auto &a, const auto &b) { return a.first < b.first; });
        std::sort(scored.begin(), nth,
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    } else {
        std::sort(scored.begin(), scored.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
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
