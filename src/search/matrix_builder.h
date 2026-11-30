#pragma once

#include "quantize.h"

#include <cstdint>
#include <vector>

namespace IMPRESS {

struct MatrixData {
  uint32_t M_max;
  uint32_t K;
  uint32_t D;
  std::vector<uint32_t> cluster_sizes;
  std::vector<uint32_t> effective_sizes;
  std::vector<int32_t> id_map_flat;
  std::vector<uint32_t> matrix_data;
};

struct ClusterStats {
  uint32_t min_size = 0;
  uint32_t max_size = 0;
  uint32_t median_size = 0;
  uint32_t p95_size = 0;
  uint32_t p99_size = 0;
  double mean_size = 0.0;
  uint64_t total_slots = 0;
  uint64_t total_vectors = 0;
  uint64_t padded_slots = 0;
  double padding_overhead = 0.0;
};

ClusterStats ComputeClusterStats(const std::vector<uint32_t> &cluster_sizes,
                                 uint32_t m_max);

MatrixData
BuildMatrixFromClusters(const float *corpus, int n_vectors, int dim,
                        const std::vector<std::vector<int>> &clusters,
                        const DatabaseQuant &dq);

std::vector<uint32_t>
BuildExtendedQuery(const std::vector<uint32_t> &quantized_query, int cluster_id,
                   int dim, uint32_t derived_l);

} // namespace IMPRESS
