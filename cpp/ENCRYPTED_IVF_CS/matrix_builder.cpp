#include "matrix_builder.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace enc_ivf {

IvfMatrixData BuildIvfMatrix(
    const float* corpus, int n_vectors, int dim, int n_clusters,
    const std::vector<int>& assignments,
    const QuantParams& qp) {

  IvfMatrixData result;
  result.K = static_cast<uint32_t>(n_clusters);
  result.D = static_cast<uint32_t>(dim);
  result.cluster_sizes.assign(static_cast<size_t>(n_clusters), 0);

  // Group vector indices by cluster.
  std::vector<std::vector<int>> cluster_members(static_cast<size_t>(n_clusters));
  for (int i = 0; i < n_vectors; ++i) {
    int c = assignments[i];
    if (c >= 0 && c < n_clusters) {
      cluster_members[c].push_back(i);
    }
  }

  // Find M_max and record cluster sizes.
  uint32_t M_max = 0;
  for (int c = 0; c < n_clusters; ++c) {
    result.cluster_sizes[c] = static_cast<uint32_t>(cluster_members[c].size());
    if (result.cluster_sizes[c] > M_max) M_max = result.cluster_sizes[c];
  }
  result.M_max = M_max;

  const size_t KD = static_cast<size_t>(n_clusters) * dim;

  // Allocate id_map and matrix with zero-fill.
  result.id_map_flat.assign(static_cast<size_t>(n_clusters) * M_max, -1);
  result.matrix_data.assign(static_cast<size_t>(M_max) * KD, 0);

  // Populate matrix: for each cluster, place quantized vectors row-by-row.
  for (int c = 0; c < n_clusters; ++c) {
    const auto& members = cluster_members[c];
    for (size_t row = 0; row < members.size(); ++row) {
      int vec_id = members[row];
      result.id_map_flat[static_cast<size_t>(c) * M_max + row] = vec_id;

      // Copy, normalize, quantize.
      std::vector<float> v(corpus + static_cast<size_t>(vec_id) * dim,
                           corpus + static_cast<size_t>(vec_id + 1) * dim);
      L2Normalize(v.data(), dim);
      std::vector<uint32_t> qv = QuantizeVec(v.data(), dim, qp);

      // Place at row `row`, columns [c*D .. (c+1)*D - 1].
      size_t offset = row * KD + static_cast<size_t>(c) * dim;
      std::copy(qv.begin(), qv.end(), result.matrix_data.begin() + offset);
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
