#pragma once

#include "quantize.h"

#include <cstdint>
#include <vector>

namespace enc_ivf {

struct IvfMatrixData {
  uint32_t M_max;                          // max cluster size (number of rows)
  uint32_t K;                              // number of clusters
  uint32_t D;                              // vector dimension
  std::vector<uint32_t> cluster_sizes;     // [K] actual size of each cluster (original assignment)
  std::vector<uint32_t> effective_sizes;   // [K] rows carrying real or duplicated data (>= cluster_sizes)
  std::vector<int32_t>  id_map_flat;       // [K * M_max] original vector ID per slot (-1 = unfilled pad)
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

// Build an IVF matrix from an overlapping clustering. Each cluster is a list
// of point IDs, and the same point may appear in multiple clusters (native
// duplication — no boundary-fill step needed). Laid out identically to
// BuildIvfMatrix: M_max = max cluster size; id_map_flat[c * M_max + row]
// stores the donor vector ID; cluster_sizes == effective_sizes (no pad rows
// are filled, they remain zero with id=-1, but there are far fewer of them).
IvfMatrixData BuildIvfMatrixFromClusters(
    const float* corpus, int n_vectors, int dim,
    const std::vector<std::vector<int>>& clusters,
    const QuantParams& qp);

// Greedily fill padding rows with duplicates of boundary vectors from other
// clusters. For each vector, its top_r nearest *non-primary* centroids are
// candidates; we rank by the ratio dist(v, alt)/dist(v, primary) (lower =
// stronger boundary candidate) and fill deficits cluster-by-cluster in that
// order. Rows filled this way carry the donor vector's original ID in
// id_map_flat; effective_sizes[c] is updated to include them. Unfilled pad
// rows (if any) remain zero and id_map_flat = -1.
void FillPaddingWithBoundaryDuplicates(
    const float* corpus, int n_vectors, int dim,
    const std::vector<float>& centroids,
    const std::vector<int>& assignments,
    IvfMatrixData& ivf,
    const QuantParams& qp,
    int top_r = 8);

// Build an extended query vector of length derived_l for probing cluster_id.
// The quantized query (dim elements) is placed at offset cluster_id*dim;
// all other positions are zero.
std::vector<uint32_t> BuildExtendedQuery(
    const std::vector<uint32_t>& quantized_query,
    int cluster_id, int dim, uint32_t derived_l);

}  // namespace enc_ivf
