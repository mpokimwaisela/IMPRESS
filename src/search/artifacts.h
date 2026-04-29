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

struct DecodeReplayDump {
  uint32_t query_index = 0;
  uint32_t probe_index = 0;
  std::vector<uint32_t> response;
  emvp::SlsnAux aux;
};

std::string MatrixPathForState(const std::string& state_path);

void SaveDecodeReplayDump(const std::string& path,
                          uint32_t query_index,
                          uint32_t probe_index,
                          const uint32_t* response,
                          size_t response_len,
                          const emvp::SlsnAux& aux);
DecodeReplayDump LoadDecodeReplayDump(const std::string& path);

void SaveBuildState(const std::string& path, const BuildState& state);
BuildState LoadBuildState(const std::string& path);

void SaveMatrixPayload(const std::string& path, const emvp::Matrix& payload);
emvp::Matrix LoadMatrixPayload(const std::string& path,
                               uint32_t expected_rows,
                               uint32_t expected_cols);

Meta BuildMetaFromState(const BuildState& state);
emvp::SlsnParams SlsnParamsFromState(const BuildState& state);

}  // namespace IMPRESS
