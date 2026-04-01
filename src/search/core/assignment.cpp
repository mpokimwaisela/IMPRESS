#include "assignment.h"

#include "math_utils.h"

#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

std::vector<int> AssignVectorsToCentroids(const std::vector<float> &vectors,
                                          int n_vectors,
                                          int dimension,
                                          const std::vector<float> &centroids,
                                          int n_clusters)
{
    if (n_vectors < 0) {
        throw std::invalid_argument("n_vectors must be non-negative");
    }
    if (dimension <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (n_clusters <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }
    if (vectors.size() != static_cast<size_t>(n_vectors) * dimension) {
        throw std::invalid_argument("vectors size must be n_vectors * dimension");
    }
    if (centroids.size() != static_cast<size_t>(n_clusters) * dimension) {
        throw std::invalid_argument("centroids size must be n_clusters * dimension");
    }

    std::vector<int> assignments(static_cast<size_t>(n_vectors), 0);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n_vectors; ++i) {
        const float *vector = vectors.data() + static_cast<size_t>(i) * dimension;
        float best = std::numeric_limits<float>::max();
        int best_cluster = 0;
        for (int c = 0; c < n_clusters; ++c) {
            const float *centroid =
                centroids.data() + static_cast<size_t>(c) * dimension;
            const float dist = ComputeL2Sqr(vector, centroid, dimension);
            if (dist < best) {
                best = dist;
                best_cluster = c;
            }
        }
        assignments[static_cast<size_t>(i)] = best_cluster;
    }

    return assignments;
}
