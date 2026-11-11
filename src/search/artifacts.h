#pragma once

#include "protocol.h"

#include "mvp/matrix.h"
#include "slsn_mvp.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace IMPRESS {

struct BuildState {
  enum class Protocol : uint32_t {
    kUnchunked = 0,
    kChunked = 1,     // OGP: one cluster per query, routed by the HNSW router
    kChunkedIvf = 2,  // IVF: one cluster per chunk in a single query, routed
                      // by the stored centroids
  };
  enum class Metric : uint32_t { kL2 = 0, kInnerProduct = 1 };

  int64_t seed = 0;
  uint32_t p = 0;
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t l = 0;
  uint32_t k_crypto = 0;
  uint32_t s = 0;
  uint32_t b = 0;
  uint32_t K = 0;
  uint32_t D = 0;
  uint32_t M_max = 0;
  std::vector<uint32_t> cluster_sizes;
  std::vector<int32_t> id_map_flat;
  std::vector<float> centroids;

  Protocol protocol = Protocol::kUnchunked;
  uint32_t chunk_B = 0;
  uint32_t chunk_l = 0;
  uint32_t chunk_k_crypto = 0;
  uint32_t chunk_n = 0;
  uint32_t chunk_s = 0;
  uint32_t chunk_b = 0;
  Metric metric = Metric::kL2;  // centroid routing (IVF states only)

  // IVF sub-centroid router (optional; router_R = 0 routes by centroids alone).
  // Per chunk the client probes the cluster k maximising
  //   (1 - router_shrink) max_r sim(q, u_kr) + router_shrink sim(q, c_k),
  // sim(q, x) = q.x (inner product) or 2 q.x - |x|^2 (L2, |q|^2 dropped),
  // u_kr = rep_scales[k] * rep_codes[(k R + r) D ...] (int8, per-cluster scale).
  uint32_t router_R = 0;
  float router_shrink = 0.0f;
  std::vector<float> rep_scales;  // K
  std::vector<int8_t> rep_codes;  // K x R x D
};

// IVF index written by `impress.py prepare ivf` (script/impress/ivf_index.py):
// <dir>/clusters.ibin  int32 (K, M) + K x M document ids (-1 = empty row)
// <dir>/centroids.fbin int32 (K, D) + K x D float32, same cluster order
// <dir>/index.txt      "key value" lines: metric, chunks, chunk_B, points,
//                      radius (max |x - centre|, 1 without a centre), ...
// <dir>/center.fbin    optional int32 (1, D) + D float32: database centre
// <dir>/subcentroids.i8bin, subcentroid_scales.fbin  with index.txt
//                      "router_reps R" (> 0) and "router_shrink s": int32
//                      (K*R, D) + int8 codes and int32 (K, 1) + float32 scales,
//                      the sub-centroid router (see BuildState)
// Cluster s lies in chunk s / chunk_B; the last chunk may hold fewer clusters.
struct IvfIndex {
  uint32_t K = 0, M = 0, D = 0, chunks = 0, chunk_B = 0;
  int64_t points = 0;
  double radius = 1.0;
  std::vector<float> center;     // D floats, or empty (no centring)
  BuildState::Metric metric = BuildState::Metric::kL2;
  std::vector<int32_t> rows;     // K x M
  std::vector<float> centroids;  // K x D
  uint32_t router_R = 0;         // 0: centroid routing
  float router_shrink = 0.0f;
  std::vector<float> rep_scales;  // K
  std::vector<int8_t> rep_codes;  // K x R x D

  // Document ids of each cluster, empty rows dropped.
  std::vector<std::vector<int>> ClusterLists() const;
};

IvfIndex LoadIvfIndex(const std::string& dir);

std::string MatrixPathForState(const std::string& state_path);

void SaveBuildState(const std::string& path, const BuildState& state);
BuildState LoadBuildState(const std::string& path);

void SaveMatrixPayload(const std::string& path, const emvp::Matrix& payload);
emvp::Matrix LoadMatrixPayload(const std::string& path,
                               uint32_t expected_rows,
                               uint32_t expected_cols);

Meta BuildMetaFromState(const BuildState& state);

// A resolved OGP index on disk: the overlapping-clusters file plus the routing
// artifacts that share its base name (<prefix>.k=<k>.OGP.o=<overlap>).
struct OgpArtifact {
  std::string base_path;     // clusters_path with the ".clusters" suffix removed
  std::string clusters_path;
  int requested_k = -1;
  std::string overlap;
  int actual_shards = -1;
  int num_points = -1;

  std::string hnsw_path() const { return base_path + ".routing.hnsw"; }
  std::string routing_partition_path() const {
    return base_path + ".routing.hnsw.routing_index_partition";
  }
};

// Resolve an OGP artifact, either from an explicit `clusters_path`, or by
// scanning the directory of `gp_prefix` for files named
// <prefix>.k=<int>.OGP.o=<overlap>.clusters. When scanning, candidates are
// filtered by requested_k (when > 0), overlap (when non-empty), and
// actual_shards (when > 0). Throws std::runtime_error on a missing/ambiguous
// match or a malformed clusters header.
OgpArtifact ResolveOgpArtifact(const std::string& gp_prefix,
                               const std::string& clusters_path,
                               int requested_k_filter,
                               const std::string& overlap_filter,
                               int actual_shards_filter);

}  // namespace IMPRESS
