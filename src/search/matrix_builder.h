#pragma once

#include "quantize.h"

#include <cstdint>
#include <vector>

namespace IMPRESS {

struct MatrixData {
  uint32_t M_max;                          // max cluster size (number of rows)
  uint32_t K;                              // number of clusters
  uint32_t D;                              // vector dimension
  std::vector<uint32_t> cluster_sizes;     // [K] actual size of each cluster (original assignment)
  std::vector<uint32_t> effective_sizes;   // [K] rows carrying real or duplicated data (>= cluster_sizes)
  std::vector<int32_t>  id_map_flat;       // [K * M_max] original vector ID per slot (-1 = unfilled pad)
  std::vector<uint32_t> matrix_data;       // [M_max * K * D] quantized Fp matrix, row-major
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

ClusterStats ComputeClusterStats(const std::vector<uint32_t>& cluster_sizes,
                                 uint32_t m_max);

// Build an IMPRESS matrix from an overlapping clustering. Each cluster is a list
// of point IDs, and the same point may appear in multiple clusters (native
// duplication — no boundary-fill step needed). M_max = max cluster size;
// id_map_flat[c * M_max + row] stores the donor vector ID; cluster_sizes ==
// effective_sizes (no pad rows are filled, they remain zero with id=-1, but
// there are far fewer of them).
// The input corpus vectors are assumed to already be normalized as needed by
// the retrieval metric before quantization and placement. Vectors are
// quantized with QuantizeDatabaseVec (score-aware, optional centre).
MatrixData BuildMatrixFromClusters(
    const float* corpus, int n_vectors, int dim,
    const std::vector<std::vector<int>>& clusters,
    const DatabaseQuant& dq);

// Build an extended query vector of length derived_l for probing cluster_id.
// The quantized query (dim elements) is placed at offset cluster_id*dim;
// all other positions are zero.
std::vector<uint32_t> BuildExtendedQuery(
    const std::vector<uint32_t>& quantized_query,
    int cluster_id, int dim, uint32_t derived_l);

}  // namespace IMPRESS
