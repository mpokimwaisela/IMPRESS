#include "k_means.h"

#include "math_utils.h"

#include <algorithm>
#include <cfloat>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

int FindNearestCentroid(const float* xi,
                        const float* centroids,
                        int n_clusters,
                        int dimension) {
    float best = FLT_MAX;
    int best_c = 0;

    for (int c = 0; c < n_clusters; ++c) {
        const float* centroid = centroids + static_cast<size_t>(c) * dimension;
        const float dist = ComputeL2Sqr(xi, centroid, dimension);
        if (dist < best) {
            best = dist;
            best_c = c;
        }
    }

    return best_c;
}

}  // namespace

KMeansQuantizer::KMeansQuantizer(int n_clusters, int dimension, int n_iter)
    : n_clusters_(n_clusters),
      dimension_(dimension),
      n_iter_(n_iter),
      centroids_(),
      rng_(std::random_device{}())
{
    if (n_clusters_ <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }
    if (dimension_ <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (n_iter_ <= 0) {
        throw std::invalid_argument("n_iter must be positive");
    }
}

void KMeansQuantizer::KMeansPlusPlusInit(const std::vector<float> &vectors,
                                        int n_samples)
{
    centroids_.assign(static_cast<size_t>(n_clusters_) * dimension_, 0.0f);

    std::uniform_int_distribution<int> uni(0, n_samples - 1);
    int first = uni(rng_);
    const float *first_vec = vectors.data() + static_cast<size_t>(first) * dimension_;
    std::copy(first_vec, first_vec + dimension_, centroids_.begin());

    std::vector<double> dist2(static_cast<size_t>(n_samples), 0.0);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_samples; ++i) {
        const float *xi = vectors.data() + static_cast<size_t>(i) * dimension_;
        dist2[static_cast<size_t>(i)] =
            static_cast<double>(ComputeL2Sqr(xi, centroids_.data(), dimension_)) + 1e-12;
    }

    for (int c = 1; c < n_clusters_; ++c) {
        double sum = 0.0;
        #pragma omp parallel for reduction(+:sum) schedule(static)
        for (int i = 0; i < n_samples; ++i) {
            sum += dist2[static_cast<size_t>(i)];
        }
        int picked = 0;
        if (sum > 0.0) {
            std::uniform_real_distribution<double> rdist(0.0, sum);
            double r = rdist(rng_);
            double acc = 0.0;
            for (int i = 0; i < n_samples; ++i) {
                acc += dist2[static_cast<size_t>(i)];
                if (acc >= r) {
                    picked = i;
                    break;
                }
            }
        } else {
            picked = uni(rng_);
        }

        float *centroid = centroids_.data() + static_cast<size_t>(c) * dimension_;
        const float *xi = vectors.data() + static_cast<size_t>(picked) * dimension_;
        std::copy(xi, xi + dimension_, centroid);

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_samples; ++i) {
            const float *xj = vectors.data() + static_cast<size_t>(i) * dimension_;
            double d = static_cast<double>(ComputeL2Sqr(xj, centroid, dimension_));
            if (d < dist2[static_cast<size_t>(i)]) {
                dist2[static_cast<size_t>(i)] = d;
            }
        }
    }
}

void KMeansQuantizer::AssignToCentroids(const std::vector<float> &vectors,
                                        int n_samples,
                                        std::vector<int> *assignments) const
{
    assignments->assign(static_cast<size_t>(n_samples), 0);
    const float* centroids = centroids_.data();

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_samples; ++i) {
        const float *xi = vectors.data() + static_cast<size_t>(i) * dimension_;
        (*assignments)[static_cast<size_t>(i)] =
            FindNearestCentroid(xi, centroids, n_clusters_, dimension_);
    }
}

void KMeansQuantizer::Train(const std::vector<float> &vectors, int n_samples)
{
    if (n_samples <= 0) {
        throw std::invalid_argument("n_samples must be positive");
    }
    if (vectors.size() != static_cast<size_t>(n_samples) * dimension_) {
        throw std::invalid_argument("vectors size must be n_samples * dimension");
    }

    KMeansPlusPlusInit(vectors, n_samples);

    std::vector<int> assignments;
    std::vector<float> new_centroids(static_cast<size_t>(n_clusters_) * dimension_, 0.0f);
    std::vector<int> counts(static_cast<size_t>(n_clusters_), 0);
    std::uniform_int_distribution<int> uni(0, n_samples - 1);
    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif
    std::vector<std::vector<float>> local_centroids(
        static_cast<size_t>(num_threads),
        std::vector<float>(static_cast<size_t>(n_clusters_) * dimension_, 0.0f));
    std::vector<std::vector<int>> local_counts(
        static_cast<size_t>(num_threads),
        std::vector<int>(static_cast<size_t>(n_clusters_), 0));

    for (int it = 0; it < n_iter_; ++it) {
        AssignToCentroids(vectors, n_samples, &assignments);

        std::fill(new_centroids.begin(), new_centroids.end(), 0.0f);
        std::fill(counts.begin(), counts.end(), 0);

        #pragma omp parallel
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            auto &local_centroid = local_centroids[static_cast<size_t>(tid)];
            auto &local_count = local_counts[static_cast<size_t>(tid)];
            std::fill(local_centroid.begin(), local_centroid.end(), 0.0f);
            std::fill(local_count.begin(), local_count.end(), 0);

            #pragma omp for schedule(static)
            for (int i = 0; i < n_samples; ++i) {
                int c = assignments[static_cast<size_t>(i)];
                local_count[static_cast<size_t>(c)]++;

                const float *xi = vectors.data() + static_cast<size_t>(i) * dimension_;
                float *acc = local_centroid.data() + static_cast<size_t>(c) * dimension_;
                for (int j = 0; j < dimension_; ++j) {
                    acc[j] += xi[j];
                }
            }
        }

        for (int t = 0; t < num_threads; ++t) {
            const auto &local_centroid = local_centroids[static_cast<size_t>(t)];
            const auto &local_count = local_counts[static_cast<size_t>(t)];
            for (int c = 0; c < n_clusters_; ++c) {
                counts[static_cast<size_t>(c)] += local_count[static_cast<size_t>(c)];
            }
            for (size_t idx = 0; idx < new_centroids.size(); ++idx) {
                new_centroids[idx] += local_centroid[idx];
            }
        }

        for (int c = 0; c < n_clusters_; ++c) {
            float *centroid = centroids_.data() + static_cast<size_t>(c) * dimension_;
            if (counts[static_cast<size_t>(c)] > 0) {
                float inv = 1.0f / static_cast<float>(counts[static_cast<size_t>(c)]);
                for (int j = 0; j < dimension_; ++j) {
                    centroid[j] = new_centroids[static_cast<size_t>(c) * dimension_ + j] * inv;
                }
            } else {
                int pick = uni(rng_);
                const float *xi = vectors.data() + static_cast<size_t>(pick) * dimension_;
                std::copy(xi, xi + dimension_, centroid);
            }
        }
    }
}

void KMeansQuantizer::TrainSubsampled(const std::vector<float> &vectors,
                                      int n_samples,
                                      int max_train_points)
{
    if (n_samples <= 0) {
        throw std::invalid_argument("n_samples must be positive");
    }
    if (vectors.size() != static_cast<size_t>(n_samples) * dimension_) {
        throw std::invalid_argument("vectors size must be n_samples * dimension");
    }

    // FAISS default: 256 * n_clusters training points
    if (max_train_points <= 0) {
        max_train_points = 256 * n_clusters_;
    }

    if (n_samples <= max_train_points) {
        // Dataset is small enough — train on all of it
        Train(vectors, n_samples);
        return;
    }

    // --- Random subsample ---
    std::vector<int> indices(static_cast<size_t>(n_samples));
    std::iota(indices.begin(), indices.end(), 0);

    // Fisher-Yates partial shuffle for the first max_train_points elements
    for (int i = 0; i < max_train_points; ++i) {
        std::uniform_int_distribution<int> dist(i, n_samples - 1);
        std::swap(indices[static_cast<size_t>(i)],
                  indices[static_cast<size_t>(dist(rng_))]);
    }

    std::vector<float> subset(static_cast<size_t>(max_train_points) * dimension_);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < max_train_points; ++i) {
        const float *src = vectors.data()
                           + static_cast<size_t>(indices[static_cast<size_t>(i)]) * dimension_;
        float *dst = subset.data() + static_cast<size_t>(i) * dimension_;
        std::copy(src, src + dimension_, dst);
    }

    std::cout << "Subsampled " << max_train_points << " / " << n_samples
              << " vectors for training\n";

    Train(subset, max_train_points);
}

void KMeansQuantizer::SetCentroids(const std::vector<float> &centroids)
{
    if (centroids.size() != static_cast<size_t>(n_clusters_) * dimension_) {
        throw std::invalid_argument("centroids size must be n_clusters * dimension");
    }
    centroids_ = centroids;
}

std::vector<int> KMeansQuantizer::Search(const std::vector<float> &query,
                                         int n_probe) const
{
    if (query.size() != static_cast<size_t>(dimension_)) {
        throw std::invalid_argument("query must match dimension");
    }
    if (centroids_.empty() || n_probe <= 0) {
        return {};
    }

    if (n_probe > n_clusters_) {
        n_probe = n_clusters_;
    }

    std::vector<std::pair<float, int>> distances;
    distances.reserve(static_cast<size_t>(n_clusters_));

    for (int c = 0; c < n_clusters_; ++c) {
        const float *centroid = centroids_.data() + static_cast<size_t>(c) * dimension_;
        float dist = ComputeL2Sqr(query.data(), centroid, dimension_);
        distances.emplace_back(dist, c);
    }

    auto nth = distances.begin() + n_probe;
    if (n_probe < n_clusters_) {
        std::nth_element(distances.begin(), nth, distances.end(),
                         [](const auto &a, const auto &b) { return a.first < b.first; });
        std::sort(distances.begin(), nth,
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    } else {
        std::sort(distances.begin(), distances.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    }

    std::vector<int> indices;
    indices.reserve(static_cast<size_t>(n_probe));
    for (int i = 0; i < n_probe; ++i) {
        indices.push_back(distances[static_cast<size_t>(i)].second);
    }
    return indices;
}
