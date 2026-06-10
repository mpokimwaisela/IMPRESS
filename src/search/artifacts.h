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
    kChunked = 1,
  };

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
};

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
