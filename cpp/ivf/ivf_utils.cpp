#include "ivf_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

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

std::vector<int> AssignToCentroids(const std::vector<float> &vectors,
                                   int n_samples,
                                   int dimension,
                                   const std::vector<float> &centroids,
                                   int n_centroids)
{
    std::vector<int> assignments(static_cast<size_t>(n_samples), 0);

    for (int i = 0; i < n_samples; ++i) {
        const float *xi = vectors.data() + static_cast<size_t>(i) * dimension;
        float best = std::numeric_limits<float>::max();
        int best_c = 0;

        for (int c = 0; c < n_centroids; ++c) {
            const float *centroid = centroids.data() + static_cast<size_t>(c) * dimension;
            float dist = L2Sqr(xi, centroid, dimension);
            if (dist < best) {
                best = dist;
                best_c = c;
            }
        }

        assignments[static_cast<size_t>(i)] = best_c;
    }

    return assignments;
}

int NextPowerOfTwo(int value)
{
    if (value <= 1) {
        return 1;
    }
    unsigned int v = static_cast<unsigned int>(value - 1);
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return static_cast<int>(v + 1);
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

    int sqrt_n = static_cast<int>(std::sqrt(static_cast<double>(n_vectors)));
    int n_clusters_by_size = n_vectors / target_list_size;
    int recommended = std::max(sqrt_n, n_clusters_by_size);
    if (recommended < 1) {
        recommended = 1;
    }

    int power_of_2 = NextPowerOfTwo(recommended);
    int max_clusters = n_vectors / 10;
    if (max_clusters < 1) {
        max_clusters = 1;
    }

    return std::min(power_of_2, max_clusters);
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
    std::vector<int> assignments = AssignToCentroids(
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

    int target_size = n_samples / n_clusters;
    int min_size = static_cast<int>(target_size * (1.0f - max_imbalance));
    int max_size = static_cast<int>(target_size * (1.0f + max_imbalance));

    KMeansQuantizer quantizer(n_clusters, dimension);
    quantizer.Train(vectors, n_samples);

    const auto &centroids = quantizer.centroids();
    std::vector<int> assignments = AssignToCentroids(
        vectors, n_samples, dimension, centroids, n_clusters);

    std::vector<int> cluster_sizes(static_cast<size_t>(n_clusters), 0);

    for (int iter = 0; iter < 10; ++iter) {
        std::fill(cluster_sizes.begin(), cluster_sizes.end(), 0);
        for (int i = 0; i < n_samples; ++i) {
            cluster_sizes[static_cast<size_t>(assignments[static_cast<size_t>(i)])]++;
        }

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

        for (int cluster_id = 0; cluster_id < n_clusters; ++cluster_id) {
            if (cluster_sizes[static_cast<size_t>(cluster_id)] <= max_size) {
                continue;
            }

            std::vector<std::pair<float, int>> distances;
            distances.reserve(static_cast<size_t>(cluster_sizes[static_cast<size_t>(cluster_id)]));

            const float *centroid = centroids.data() + static_cast<size_t>(cluster_id) * dimension;
            for (int i = 0; i < n_samples; ++i) {
                if (assignments[static_cast<size_t>(i)] != cluster_id) {
                    continue;
                }
                const float *xi = vectors.data() + static_cast<size_t>(i) * dimension;
                float dist = L2Sqr(xi, centroid, dimension);
                distances.emplace_back(dist, i);
            }

            int n_to_move = cluster_sizes[static_cast<size_t>(cluster_id)] - max_size;
            if (n_to_move <= 0 || distances.empty()) {
                continue;
            }

            if (n_to_move < static_cast<int>(distances.size())) {
                std::nth_element(distances.begin(),
                                 distances.end() - n_to_move,
                                 distances.end(),
                                 [](const auto &a, const auto &b) { return a.first < b.first; });
            }

            for (int idx = static_cast<int>(distances.size()) - 1;
                 idx >= 0 && n_to_move > 0;
                 --idx, --n_to_move) {
                const float *xi = vectors.data() + static_cast<size_t>(distances[static_cast<size_t>(idx)].second) * dimension;

                float best = std::numeric_limits<float>::max();
                int best_c = -1;
                for (int c = 0; c < n_clusters; ++c) {
                    if (c == cluster_id || cluster_sizes[static_cast<size_t>(c)] >= max_size) {
                        continue;
                    }
                    const float *cc = centroids.data() + static_cast<size_t>(c) * dimension;
                    float dist = L2Sqr(xi, cc, dimension);
                    if (dist < best) {
                        best = dist;
                        best_c = c;
                    }
                }

                if (best_c >= 0) {
                    // Update sizes only (matches the simplified Python logic).
                    cluster_sizes[static_cast<size_t>(cluster_id)]--;
                    cluster_sizes[static_cast<size_t>(best_c)]++;
                }
            }
        }
    }

    return {centroids, assignments};
}
