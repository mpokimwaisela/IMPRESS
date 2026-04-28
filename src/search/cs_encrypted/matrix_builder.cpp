#include "matrix_builder.h"

#include "math_utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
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
  result.effective_sizes = result.cluster_sizes;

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

IvfMatrixData BuildIvfMatrixFromClusters(
    const float* corpus, int n_vectors, int dim,
    const std::vector<std::vector<int>>& clusters,
    const QuantParams& qp) {

  IvfMatrixData result;
  const int n_clusters = static_cast<int>(clusters.size());
  result.K = static_cast<uint32_t>(n_clusters);
  result.D = static_cast<uint32_t>(dim);
  result.cluster_sizes.assign(static_cast<size_t>(n_clusters), 0);

  uint32_t M_max = 0;
  for (int c = 0; c < n_clusters; ++c) {
    const uint32_t sz = static_cast<uint32_t>(clusters[c].size());
    result.cluster_sizes[c] = sz;
    if (sz > M_max) M_max = sz;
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
    const auto& cl = clusters[c];
    for (size_t row = 0; row < cl.size(); ++row) {
      const int vec_id = cl[row];
      if (vec_id < 0 || vec_id >= n_vectors) continue;
      result.id_map_flat[static_cast<size_t>(c) * M_max + row] = vec_id;
      const float* v = corpus + static_cast<size_t>(vec_id) * dim;
      uint32_t* dst = result.matrix_data.data() + row * KD +
                      static_cast<size_t>(c) * dim;
      for (int j = 0; j < dim; ++j) {
        dst[j] = QuantizeScalar(v[j], qp);
      }
    }
  }

  return result;
}

namespace {

struct BoundaryCandidate {
  float ratio;       // dist(v, alt) / dist(v, primary); lower = stronger candidate
  int32_t vec_id;
  int32_t alt_cluster;
};

}  // namespace

void FillPaddingWithBoundaryDuplicates(
    const float* corpus, int n_vectors, int dim,
    const std::vector<float>& centroids,
    const std::vector<int>& assignments,
    IvfMatrixData& ivf,
    const QuantParams& qp,
    int top_r) {

  const int K = static_cast<int>(ivf.K);
  const uint32_t M_max = ivf.M_max;
  if (K <= 1 || M_max == 0) return;

  const size_t KD = static_cast<size_t>(K) * dim;

  std::vector<uint32_t> deficit(static_cast<size_t>(K));
  size_t total_deficit = 0;
  for (int c = 0; c < K; ++c) {
    deficit[c] = M_max - ivf.effective_sizes[c];
    total_deficit += deficit[c];
  }
  if (total_deficit == 0) return;

  if (top_r < 1) top_r = 1;
  if (top_r > K - 1) top_r = K - 1;

  // Build candidates: for each vector, find its top_r nearest non-primary
  // centroids and emit one candidate per (vec, alt_cluster).
  std::vector<BoundaryCandidate> candidates;
  candidates.reserve(static_cast<size_t>(n_vectors) *
                     static_cast<size_t>(top_r));

  // Thread-local scratch, but keep code simple — this pass is O(N*K*D) and
  // dominates only at build time.
#if defined(_OPENMP)
#pragma omp parallel
#endif
  {
    std::vector<std::pair<float, int>> dists;
    dists.reserve(static_cast<size_t>(K));
    std::vector<BoundaryCandidate> local;
    local.reserve(1024);

#if defined(_OPENMP)
#pragma omp for schedule(static) nowait
#endif
    for (int v = 0; v < n_vectors; ++v) {
      const int primary = assignments[static_cast<size_t>(v)];
      if (primary < 0 || primary >= K) continue;
      const float* vec = corpus + static_cast<size_t>(v) * dim;
      const float* c_primary = centroids.data() +
                               static_cast<size_t>(primary) * dim;
      const float d_primary = ComputeL2Sqr(vec, c_primary, dim);
      const float inv_primary = (d_primary > 1e-12f) ? 1.0f / d_primary : 1.0f;

      dists.clear();
      for (int c = 0; c < K; ++c) {
        if (c == primary) continue;
        const float* cen = centroids.data() +
                           static_cast<size_t>(c) * dim;
        dists.emplace_back(ComputeL2Sqr(vec, cen, dim), c);
      }

      const int r = std::min(top_r, static_cast<int>(dists.size()));
      std::nth_element(
          dists.begin(), dists.begin() + r, dists.end(),
          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first < b.first;
          });
      for (int i = 0; i < r; ++i) {
        const float ratio = dists[i].first * inv_primary;
        local.push_back({ratio, v, dists[i].second});
      }
    }

#if defined(_OPENMP)
#pragma omp critical
#endif
    {
      candidates.insert(candidates.end(), local.begin(), local.end());
    }
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const BoundaryCandidate& a, const BoundaryCandidate& b) {
              return a.ratio < b.ratio;
            });

  // Greedy fill. Each (v, alt_cluster) pair appears at most once in candidates
  // (we skip alt == primary when building), so no within-cluster dedup set is
  // needed. A single vector may be duplicated into up to top_r distinct
  // clusters, which is the intended behavior for strong boundary vectors.
  size_t remaining = total_deficit;
  for (const auto& cand : candidates) {
    if (remaining == 0) break;
    const int c = cand.alt_cluster;
    const int v = cand.vec_id;
    if (deficit[static_cast<size_t>(c)] == 0) continue;

    const uint32_t row = ivf.effective_sizes[static_cast<size_t>(c)];
    ivf.effective_sizes[static_cast<size_t>(c)] = row + 1;
    deficit[static_cast<size_t>(c)] -= 1;
    remaining -= 1;

    ivf.id_map_flat[static_cast<size_t>(c) * M_max + row] = v;

    const float* src = corpus + static_cast<size_t>(v) * dim;
    uint32_t* dst = ivf.matrix_data.data() + static_cast<size_t>(row) * KD +
                    static_cast<size_t>(c) * dim;
    for (int j = 0; j < dim; ++j) {
      dst[j] = QuantizeScalar(src[j], qp);
    }
  }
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
