#pragma once

#include "quantize.h"

#include <cstdint>
#include <vector>

namespace enc_ivf {

struct IvfMatrixData {
  uint32_t M_max;                          // max cluster size (number of rows)
  uint32_t K;                              // number of clusters
  uint32_t D;                              // vector dimension
  std::vector<uint32_t> cluster_sizes;     // [K] actual size of each cluster
  std::vector<int32_t>  id_map_flat;       // [K * M_max] original vector ID per slot (-1 = pad)
  std::vector<uint32_t> matrix_data;       // [M_max * K * D] quantized Fp matrix, row-major
};

// Build the M_max x (K*D) quantized IVF matrix.
// The input corpus vectors are assumed to already be normalized as needed
// by the retrieval metric before quantization and placement.
// assignments[i] = cluster ID for corpus vector i.
IvfMatrixData BuildIvfMatrix(
    const float* corpus, int n_vectors, int dim, int n_clusters,
    const std::vector<int>& assignments,
    const QuantParams& qp);

// Build an extended query vector of length derived_l for probing cluster_id.
// The quantized query (dim elements) is placed at offset cluster_id*dim;
// all other positions are zero.
std::vector<uint32_t> BuildExtendedQuery(
    const std::vector<uint32_t>& quantized_query,
    int cluster_id, int dim, uint32_t derived_l);

}  // namespace enc_ivf
