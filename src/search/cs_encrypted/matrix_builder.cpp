#include "matrix_builder.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace enc_ivf {

namespace {

inline uint32_t QuantizeScalar(float value, const QuantParams& qp) {
  const int32_t scaled = static_cast<int32_t>(std::round(value * qp.scale));
  return (scaled >= 0) ? static_cast<uint32_t>(scaled)
                       : static_cast<uint32_t>(static_cast<int64_t>(qp.p) + scaled);
}

}  // namespace

IvfMatrixData BuildIvfMatrix(
    const float* corpus, int n_vectors, int dim, int n_clusters,
    const std::vector<int>& assignments,
    const QuantParams& qp) {

  IvfMatrixData result;
  result.K = static_cast<uint32_t>(n_clusters);
  result.D = static_cast<uint32_t>(dim);
  result.cluster_sizes.assign(static_cast<size_t>(n_clusters), 0);

  // First pass: count cluster sizes and record each vector's row index inside
  // its assigned cluster. This preserves input order without building a
  // vector-of-vectors membership structure.
  std::vector<uint32_t> row_indices(static_cast<size_t>(n_vectors), 0);
  for (int i = 0; i < n_vectors; ++i) {
    int c = assignments[i];
    if (c >= 0 && c < n_clusters) {
      row_indices[static_cast<size_t>(i)] =
          result.cluster_sizes[static_cast<size_t>(c)]++;
    }
  }

  uint32_t M_max = 0;
  for (uint32_t size : result.cluster_sizes) {
    if (size > M_max) {
      M_max = size;
    }
  }
  result.M_max = M_max;

  const size_t KD = static_cast<size_t>(n_clusters) * dim;

  // Allocate id_map and matrix with zero-fill. Unused cluster slices and padded
  // rows remain zero.
  result.id_map_flat.assign(static_cast<size_t>(n_clusters) * M_max, -1);
  result.matrix_data.assign(static_cast<size_t>(M_max) * KD, 0);

  // Second pass: quantize and scatter directly into the final row-major matrix.
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int vec_id = 0; vec_id < n_vectors; ++vec_id) {
    const int c = assignments[static_cast<size_t>(vec_id)];
    if (c < 0 || c >= n_clusters) {
      continue;
    }

    const size_t row = row_indices[static_cast<size_t>(vec_id)];
    result.id_map_flat[static_cast<size_t>(c) * M_max + row] = vec_id;

    const float* v = corpus + static_cast<size_t>(vec_id) * dim;
    uint32_t* dst =
        result.matrix_data.data() + row * KD + static_cast<size_t>(c) * dim;
    for (int j = 0; j < dim; ++j) {
      dst[j] = QuantizeScalar(v[j], qp);
    }
  }

  return result;
}

std::vector<uint32_t> BuildExtendedQuery(
    const std::vector<uint32_t>& quantized_query,
    int cluster_id, int dim, uint32_t derived_l) {

  std::vector<uint32_t> extended(derived_l, 0);
  size_t offset = static_cast<size_t>(cluster_id) * dim;
  if (offset + dim <= derived_l) {
    std::copy(quantized_query.begin(),
              quantized_query.begin() + dim,
              extended.begin() + offset);
  }
  return extended;
}

}  // namespace enc_ivf
