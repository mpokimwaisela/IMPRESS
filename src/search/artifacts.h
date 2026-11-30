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
    kChunkedIvf = 2,
  };
  enum class Metric : uint32_t { kL2 = 0, kInnerProduct = 1 };

  emvp::Key128 key{};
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
  Metric metric = Metric::kL2;

  uint32_t router_R = 0;
  float router_shrink = 0.0f;
  std::vector<float> rep_scales;
  std::vector<int8_t> rep_codes;
};

struct IvfIndex {
  uint32_t K = 0, M = 0, D = 0, chunks = 0, chunk_B = 0;
  int64_t points = 0;
  double radius = 1.0;
  std::vector<float> center;
  BuildState::Metric metric = BuildState::Metric::kL2;
  std::vector<int32_t> rows;
  std::vector<float> centroids;
  uint32_t router_R = 0;
  float router_shrink = 0.0f;
  std::vector<float> rep_scales;
  std::vector<int8_t> rep_codes;

  std::vector<std::vector<int>> ClusterLists() const;
};

IvfIndex LoadIvfIndex(const std::string &dir);

std::string MatrixPathForState(const std::string &state_path);

void SaveBuildState(const std::string &path, const BuildState &state);
BuildState LoadBuildState(const std::string &path);

void SaveMatrixPayload(const std::string &path, const emvp::Matrix &payload);

Meta BuildMetaFromState(const BuildState &state);

} // namespace IMPRESS
