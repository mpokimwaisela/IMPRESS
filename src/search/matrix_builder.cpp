#include "matrix_builder.h"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace IMPRESS {

ClusterStats ComputeClusterStats(const std::vector<uint32_t> &cluster_sizes,
                                 uint32_t m_max) {
  ClusterStats stats;
  if (cluster_sizes.empty()) {
    return stats;
  }

  std::vector<uint32_t> sorted = cluster_sizes;
  std::sort(sorted.begin(), sorted.end());

  stats.min_size = sorted.front();
  stats.max_size = sorted.back();
  stats.median_size = sorted[sorted.size() / 2];
  stats.p95_size = sorted[(sorted.size() - 1) * 95 / 100];
  stats.p99_size = sorted[(sorted.size() - 1) * 99 / 100];
  stats.total_vectors =
      std::accumulate(cluster_sizes.begin(), cluster_sizes.end(), uint64_t{0});
  stats.mean_size = static_cast<double>(stats.total_vectors) /
                    static_cast<double>(cluster_sizes.size());
  stats.total_slots = static_cast<uint64_t>(cluster_sizes.size()) * m_max;
  stats.padded_slots = stats.total_slots - stats.total_vectors;
  if (stats.total_vectors != 0) {
    stats.padding_overhead = static_cast<double>(stats.total_slots) /
                             static_cast<double>(stats.total_vectors);
  }
  return stats;
}

MatrixData
BuildMatrixFromClusters(const float *corpus, int n_vectors, int dim,
                        const std::vector<std::vector<int>> &clusters,
                        const DatabaseQuant &dq) {

  MatrixData result;
  const int n_clusters = static_cast<int>(clusters.size());
  result.K = static_cast<uint32_t>(n_clusters);
  result.D = static_cast<uint32_t>(dim);
  result.cluster_sizes.assign(static_cast<size_t>(n_clusters), 0);

  uint32_t M_max = 0;
  for (int c = 0; c < n_clusters; ++c) {
    const uint32_t sz = static_cast<uint32_t>(clusters[c].size());
    result.cluster_sizes[c] = sz;
    if (sz > M_max)
      M_max = sz;
  }
  result.M_max = M_max;
  result.effective_sizes = result.cluster_sizes;

  const size_t KD = static_cast<size_t>(n_clusters) * dim;
  result.id_map_flat.assign(static_cast<size_t>(n_clusters) * M_max, -1);
  result.matrix_data.assign(static_cast<size_t>(M_max) * KD, 0);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int c = 0; c < n_clusters; ++c) {
    const auto &cl = clusters[c];
    for (size_t row = 0; row < cl.size(); ++row) {
      const int vec_id = cl[row];
      if (vec_id < 0 || vec_id >= n_vectors)
        continue;
      result.id_map_flat[static_cast<size_t>(c) * M_max + row] = vec_id;
      const float *v = corpus + static_cast<size_t>(vec_id) * dim;
      uint32_t *dst =
          result.matrix_data.data() + row * KD + static_cast<size_t>(c) * dim;
      QuantizeDatabaseVec(v, dim, dq, dst);
    }
  }

  return result;
}

std::vector<uint32_t>
BuildExtendedQuery(const std::vector<uint32_t> &quantized_query, int cluster_id,
                   int dim, uint32_t derived_l) {

  std::vector<uint32_t> extended(derived_l, 0);
  size_t offset = static_cast<size_t>(cluster_id) * dim;
  if (offset + dim <= derived_l) {
    std::copy(quantized_query.begin(), quantized_query.begin() + dim,
              extended.begin() + offset);
  }
  return extended;
}

} // namespace IMPRESS
