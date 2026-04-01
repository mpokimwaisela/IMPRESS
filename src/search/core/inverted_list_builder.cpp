#include "inverted_list_builder.h"

#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

void AppendToInvertedLists(std::vector<InvertedList> *lists,
                           int dimension,
                           const std::vector<float> &vectors,
                           int n_vectors,
                           const std::vector<int> &assignments,
                           const std::vector<int> *ids)
{
    if (lists == nullptr) {
        throw std::invalid_argument("lists must not be null");
    }
    if (dimension <= 0) {
        throw std::invalid_argument("dimension must be positive");
    }
    if (n_vectors < 0) {
        throw std::invalid_argument("n_vectors must be non-negative");
    }
    if (vectors.size() != static_cast<size_t>(n_vectors) * dimension) {
        throw std::invalid_argument("vectors size must be n_vectors * dimension");
    }
    if (assignments.size() != static_cast<size_t>(n_vectors)) {
        throw std::invalid_argument("assignments size must match n_vectors");
    }
    if (ids && ids->size() != static_cast<size_t>(n_vectors)) {
        throw std::invalid_argument("ids size must match n_vectors");
    }

    const int n_clusters = static_cast<int>(lists->size());
    for (int cluster_id : assignments) {
        if (cluster_id < 0 || cluster_id >= n_clusters) {
            throw std::out_of_range("assignment cluster id out of range");
        }
    }
    if (n_vectors == 0) {
        return;
    }

    int num_threads = 1;
#ifdef _OPENMP
    num_threads = omp_get_max_threads();
#endif

    std::vector<std::vector<int>> local_counts(
        static_cast<size_t>(num_threads),
        std::vector<int>(static_cast<size_t>(n_clusters), 0));

#pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        auto &local = local_counts[static_cast<size_t>(tid)];

#pragma omp for schedule(static)
        for (int i = 0; i < n_vectors; ++i) {
            const int cluster_id = assignments[static_cast<size_t>(i)];
            local[static_cast<size_t>(cluster_id)]++;
        }
    }

    std::vector<int> counts(static_cast<size_t>(n_clusters), 0);
    for (int t = 0; t < num_threads; ++t) {
        const auto &local = local_counts[static_cast<size_t>(t)];
        for (int c = 0; c < n_clusters; ++c) {
            counts[static_cast<size_t>(c)] += local[static_cast<size_t>(c)];
        }
    }

    std::vector<size_t> base_ids(static_cast<size_t>(n_clusters), 0);
    std::vector<size_t> base_vectors(static_cast<size_t>(n_clusters), 0);
    for (int c = 0; c < n_clusters; ++c) {
        InvertedList &list = (*lists)[static_cast<size_t>(c)];
        base_ids[static_cast<size_t>(c)] = list.ids.size();
        base_vectors[static_cast<size_t>(c)] = list.vectors.size();
        if (counts[static_cast<size_t>(c)] <= 0) {
            continue;
        }
        list.ids.resize(base_ids[static_cast<size_t>(c)] +
                        static_cast<size_t>(counts[static_cast<size_t>(c)]));
        list.vectors.resize(base_vectors[static_cast<size_t>(c)] +
                            static_cast<size_t>(counts[static_cast<size_t>(c)]) *
                                dimension);
    }

    std::vector<int> write_offsets(static_cast<size_t>(n_clusters), 0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_vectors; ++i) {
        const int cluster_id = assignments[static_cast<size_t>(i)];
        int offset = 0;
#pragma omp atomic capture
        offset = write_offsets[static_cast<size_t>(cluster_id)]++;

        InvertedList &list = (*lists)[static_cast<size_t>(cluster_id)];
        const int vector_id = ids ? (*ids)[static_cast<size_t>(i)] : i;
        const size_t id_offset =
            base_ids[static_cast<size_t>(cluster_id)] + static_cast<size_t>(offset);
        list.ids[id_offset] = vector_id;

        const float *src = vectors.data() + static_cast<size_t>(i) * dimension;
        const size_t vector_offset =
            base_vectors[static_cast<size_t>(cluster_id)] +
            static_cast<size_t>(offset) * dimension;
        float *dst = list.vectors.data() + vector_offset;
        for (int d = 0; d < dimension; ++d) {
            dst[d] = src[d];
        }
    }
}

std::vector<InvertedList> BuildInvertedLists(int n_clusters,
                                             int dimension,
                                             const std::vector<float> &vectors,
                                             int n_vectors,
                                             const std::vector<int> &assignments,
                                             const std::vector<int> *ids)
{
    if (n_clusters <= 0) {
        throw std::invalid_argument("n_clusters must be positive");
    }

    std::vector<InvertedList> lists(static_cast<size_t>(n_clusters));
    AppendToInvertedLists(&lists, dimension, vectors, n_vectors, assignments, ids);
    return lists;
}
