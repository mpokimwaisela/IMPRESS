#include "ivf_utils.h"

#include "assignment.h"
#include "math_utils.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace {

std::vector<int> ComputeClusterSizes(const std::vector<int> &assignments, int n_clusters)
{
    std::vector<int> cluster_sizes(static_cast<size_t>(n_clusters), 0);
    for (int assignment : assignments) {
        if (assignment >= 0 && assignment < n_clusters) {
            cluster_sizes[static_cast<size_t>(assignment)]++;
        }
    }
    return cluster_sizes;
}

std::vector<float> RecomputeCentroids(const std::vector<float> &vectors,
                                      int n_samples,
                                      int dimension,
                                      const std::vector<int> &assignments,
                                      const std::vector<float> &fallback_centroids,
                                      int n_clusters)
{
    std::vector<float> centroids(static_cast<size_t>(n_clusters) * dimension, 0.0f);
    std::vector<int> counts(static_cast<size_t>(n_clusters), 0);

    for (int i = 0; i < n_samples; ++i) {
        const int c = assignments[static_cast<size_t>(i)];
        if (c < 0 || c >= n_clusters) {
            continue;
        }
        counts[static_cast<size_t>(c)]++;
        const float *xi = vectors.data() + static_cast<size_t>(i) * dimension;
        float *acc = centroids.data() + static_cast<size_t>(c) * dimension;
        for (int j = 0; j < dimension; ++j) {
            acc[j] += xi[j];
        }
    }

    for (int c = 0; c < n_clusters; ++c) {
        float *centroid = centroids.data() + static_cast<size_t>(c) * dimension;
        if (counts[static_cast<size_t>(c)] > 0) {
            const float inv = 1.0f / static_cast<float>(counts[static_cast<size_t>(c)]);
            for (int j = 0; j < dimension; ++j) {
                centroid[j] *= inv;
            }
        } else {
            const float *src = fallback_centroids.data() + static_cast<size_t>(c) * dimension;
            std::copy(src, src + dimension, centroid);
        }
    }

    return centroids;
}

} // namespace

int CalculateOptimalClusters(int n_vectors, int target_list_size)
{
    if (n_vectors <= 0) {
        throw std::invalid_argument("n_vectors must be positive");
    }
    if (target_list_size <= 0) {
        throw std::invalid_argument("target_list_size must be positive");
    }

    const int n_clusters_by_size =
        static_cast<int>((static_cast<int64_t>(n_vectors) + target_list_size - 1) /
                         target_list_size);
    int recommended = std::max(1, n_clusters_by_size);
    if (recommended < 1) {
        recommended = 1;
    }

    int max_clusters = n_vectors / 10;
    if (max_clusters < 1) {
        max_clusters = 1;
    }

    return std::min(recommended, max_clusters);
}

int CalculateEncryptedOptimalClusters(int n_vectors, int dimension,
                                      int target_list_size,
                                      int max_plaintext_width)
{
    if (dimension <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (max_plaintext_width <= 0) {
        return CalculateOptimalClusters(n_vectors, target_list_size);
    }

    const int by_size = CalculateOptimalClusters(n_vectors, target_list_size);
    const int by_width = std::max(1, max_plaintext_width / dimension);
    return std::min(by_size, by_width);
}

std::vector<float> AdvancedCentroidSelection::HierarchicalKMeans(
    const std::vector<float> &vectors,
    int n_samples,
    int dimension,
    int n_clusters,
    int branching_factor)
{
    if (n_samples <= 0) {
        throw std::invalid_argument("n_samples must be positive");
    }
    if (dimension <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (n_clusters <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }
    if (branching_factor <= 0) {
        throw std::invalid_argument("branching_factor must be positive");
    }
    if (vectors.size() != static_cast<size_t>(n_samples) * dimension) {
        throw std::invalid_argument("vectors size must be n_samples * dimension");
    }

    if (n_clusters <= branching_factor) {
        KMeansQuantizer quantizer(n_clusters, dimension);
        quantizer.Train(vectors, n_samples);
        return quantizer.centroids();
    }

    KMeansQuantizer level_quantizer(branching_factor, dimension);
    level_quantizer.Train(vectors, n_samples);

    const auto &level_centroids = level_quantizer.centroids();
    std::vector<int> assignments = AssignVectorsToCentroids(
        vectors, n_samples, dimension, level_centroids, branching_factor);

    int centroids_per_branch = n_clusters / branching_factor;
    if (centroids_per_branch < 1) {
        centroids_per_branch = 1;
    }

    std::vector<float> all_centroids;

    for (int branch = 0; branch < branching_factor; ++branch) {
        std::vector<float> branch_vectors;
        int branch_count = 0;

        for (int i = 0; i < n_samples; ++i) {
            if (assignments[static_cast<size_t>(i)] == branch) {
                const float *xi = vectors.data() + static_cast<size_t>(i) * dimension;
                branch_vectors.insert(branch_vectors.end(), xi, xi + dimension);
                branch_count++;
            }
        }

        if (branch_count == 0) {
            continue;
        }

        if (branch_count > centroids_per_branch) {
            std::vector<float> branch_centroids = HierarchicalKMeans(
                branch_vectors, branch_count, dimension, centroids_per_branch, branching_factor);
            all_centroids.insert(all_centroids.end(),
                                 branch_centroids.begin(),
                                 branch_centroids.end());
        } else {
            all_centroids.insert(all_centroids.end(),
                                 branch_vectors.begin(),
                                 branch_vectors.end());
        }
    }

    int total_centroids = static_cast<int>(all_centroids.size() / dimension);
    if (total_centroids > n_clusters) {
        all_centroids.resize(static_cast<size_t>(n_clusters) * dimension);
    }

    return all_centroids;
}

std::pair<std::vector<float>, std::vector<int>> AdvancedCentroidSelection::BalancedClustering(
    const std::vector<float> &vectors,
    int n_samples,
    int dimension,
    int n_clusters,
    float max_imbalance)
{
    if (n_samples <= 0) {
        throw std::invalid_argument("n_samples must be positive");
    }
    if (dimension <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (n_clusters <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }
    if (vectors.size() != static_cast<size_t>(n_samples) * dimension) {
        throw std::invalid_argument("vectors size must be n_samples * dimension");
    }

    KMeansQuantizer quantizer(n_clusters, dimension);
    quantizer.Train(vectors, n_samples);

    const auto &centroids = quantizer.centroids();
    std::vector<int> assignments = AssignVectorsToCentroids(
        vectors, n_samples, dimension, centroids, n_clusters);
    return RebalanceClustering(vectors, n_samples, dimension, centroids, assignments,
                               max_imbalance, 10);
}

std::pair<std::vector<float>, std::vector<int>> AdvancedCentroidSelection::RebalanceClustering(
    const std::vector<float> &vectors,
    int n_samples,
    int dimension,
    const std::vector<float> &initial_centroids,
    const std::vector<int> &initial_assignments,
    float max_imbalance,
    int max_iters)
{
    if (n_samples <= 0) {
        throw std::invalid_argument("n_samples must be positive");
    }
    if (dimension <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (initial_assignments.size() != static_cast<size_t>(n_samples)) {
        throw std::invalid_argument("assignments size must match n_samples");
    }
    if (initial_centroids.empty() || initial_centroids.size() % static_cast<size_t>(dimension) != 0) {
        throw std::invalid_argument("initial_centroids size must be a multiple of dimension");
    }

    const int n_clusters = static_cast<int>(initial_centroids.size() / static_cast<size_t>(dimension));
    const int target_size = n_samples / n_clusters;
    const int min_size = static_cast<int>(target_size * (1.0f - max_imbalance));
    const int max_size = static_cast<int>(std::ceil(target_size * (1.0f + max_imbalance)));

    std::vector<int> assignments = initial_assignments;
    std::vector<float> centroids = initial_centroids;

    for (int iter = 0; iter < max_iters; ++iter) {
        std::vector<int> cluster_sizes = ComputeClusterSizes(assignments, n_clusters);

        bool balanced = true;
        for (int c = 0; c < n_clusters; ++c) {
            if (cluster_sizes[static_cast<size_t>(c)] < min_size ||
                cluster_sizes[static_cast<size_t>(c)] > max_size) {
                balanced = false;
                break;
            }
        }
        if (balanced) {
            break;
        }

        std::vector<std::vector<int>> cluster_members(static_cast<size_t>(n_clusters));
        cluster_members.reserve(static_cast<size_t>(n_clusters));
        for (int i = 0; i < n_samples; ++i) {
            const int c = assignments[static_cast<size_t>(i)];
            if (c >= 0 && c < n_clusters) {
                cluster_members[static_cast<size_t>(c)].push_back(i);
            }
        }

        bool moved_any = false;
        for (int cluster_id = 0; cluster_id < n_clusters; ++cluster_id) {
            int n_to_move = cluster_sizes[static_cast<size_t>(cluster_id)] - max_size;
            if (n_to_move <= 0) {
                continue;
            }

            std::vector<std::pair<float, int>> distances;
            distances.reserve(cluster_members[static_cast<size_t>(cluster_id)].size());

            const float *centroid =
                centroids.data() + static_cast<size_t>(cluster_id) * dimension;
            for (int vec_id : cluster_members[static_cast<size_t>(cluster_id)]) {
                const float *xi = vectors.data() + static_cast<size_t>(vec_id) * dimension;
                const float dist = ComputeL2Sqr(xi, centroid, dimension);
                distances.emplace_back(dist, vec_id);
            }

            if (n_to_move < static_cast<int>(distances.size())) {
                std::nth_element(distances.begin(),
                                 distances.end() - n_to_move,
                                 distances.end(),
                                 [](const auto &a, const auto &b) { return a.first < b.first; });
            }

            for (int idx = static_cast<int>(distances.size()) - 1;
                 idx >= 0 && n_to_move > 0;
                 --idx) {
                const int vec_id = distances[static_cast<size_t>(idx)].second;
                const float *xi = vectors.data() + static_cast<size_t>(vec_id) * dimension;

                float best_underfull = std::numeric_limits<float>::max();
                int best_underfull_c = -1;
                float best_nonfull = std::numeric_limits<float>::max();
                int best_nonfull_c = -1;
                for (int c = 0; c < n_clusters; ++c) {
                    if (c == cluster_id || cluster_sizes[static_cast<size_t>(c)] >= max_size) {
                        continue;
                    }
                    const float *cc = centroids.data() + static_cast<size_t>(c) * dimension;
                    const float dist = ComputeL2Sqr(xi, cc, dimension);
                    if (cluster_sizes[static_cast<size_t>(c)] < min_size) {
                        if (dist < best_underfull) {
                            best_underfull = dist;
                            best_underfull_c = c;
                        }
                    } else if (dist < best_nonfull) {
                        best_nonfull = dist;
                        best_nonfull_c = c;
                    }
                }

                const int best_c =
                    (best_underfull_c >= 0) ? best_underfull_c : best_nonfull_c;
                if (best_c >= 0) {
                    assignments[static_cast<size_t>(vec_id)] = best_c;
                    cluster_sizes[static_cast<size_t>(cluster_id)]--;
                    cluster_sizes[static_cast<size_t>(best_c)]++;
                    --n_to_move;
                    moved_any = true;
                }
            }
        }

        if (!moved_any) {
            break;
        }

        centroids = RecomputeCentroids(vectors, n_samples, dimension, assignments,
                                       centroids, n_clusters);
    }

    return {std::move(centroids), std::move(assignments)};
}
