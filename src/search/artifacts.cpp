#include "artifacts.h"

#include <fstream>
#include <stdexcept>

namespace IMPRESS {

namespace {

constexpr uint32_t kDecodeReplayMagic = 0x44525031u;  // DRP1
constexpr uint32_t kDecodeReplayVersion = 1u;
constexpr uint32_t kBuildStateOptionalMagic = 0x42535432u;  // BST2

}  // namespace

std::string MatrixPathForState(const std::string& state_path) {
  return state_path + ".payload.bin";
}

void SaveDecodeReplayDump(const std::string& path,
                          uint32_t query_index,
                          uint32_t probe_index,
                          const uint32_t* response,
                          size_t response_len,
                          const emvp::SlsnAux& aux) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open decode replay dump: " + path);
  }

  const uint32_t response_count = static_cast<uint32_t>(response_len);
  const uint32_t coeff_count = static_cast<uint32_t>(aux.coeff.size());
  const uint32_t mask_count = static_cast<uint32_t>(aux.masks.size());

  out.write(reinterpret_cast<const char*>(&kDecodeReplayMagic),
            sizeof(kDecodeReplayMagic));
  out.write(reinterpret_cast<const char*>(&kDecodeReplayVersion),
            sizeof(kDecodeReplayVersion));
  out.write(reinterpret_cast<const char*>(&query_index), sizeof(query_index));
  out.write(reinterpret_cast<const char*>(&probe_index), sizeof(probe_index));
  out.write(reinterpret_cast<const char*>(&response_count),
            sizeof(response_count));
  out.write(reinterpret_cast<const char*>(&coeff_count), sizeof(coeff_count));
  out.write(reinterpret_cast<const char*>(&mask_count), sizeof(mask_count));
  out.write(reinterpret_cast<const char*>(response),
            static_cast<std::streamsize>(response_count * sizeof(uint32_t)));
  out.write(reinterpret_cast<const char*>(aux.coeff.data()),
            static_cast<std::streamsize>(coeff_count * sizeof(uint32_t)));
  out.write(reinterpret_cast<const char*>(aux.masks.data()),
            static_cast<std::streamsize>(mask_count * sizeof(uint32_t)));
  if (!out) {
    throw std::runtime_error("Failed writing decode replay dump: " + path);
  }
}

DecodeReplayDump LoadDecodeReplayDump(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open decode replay dump: " + path);
  }

  uint32_t magic = 0;
  uint32_t version = 0;
  DecodeReplayDump dump;
  uint32_t response_count = 0;
  uint32_t coeff_count = 0;
  uint32_t mask_count = 0;

  in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
  in.read(reinterpret_cast<char*>(&version), sizeof(version));
  in.read(reinterpret_cast<char*>(&dump.query_index), sizeof(dump.query_index));
  in.read(reinterpret_cast<char*>(&dump.probe_index), sizeof(dump.probe_index));
  in.read(reinterpret_cast<char*>(&response_count), sizeof(response_count));
  in.read(reinterpret_cast<char*>(&coeff_count), sizeof(coeff_count));
  in.read(reinterpret_cast<char*>(&mask_count), sizeof(mask_count));
  if (!in) {
    throw std::runtime_error("Failed reading decode replay dump header: " +
                             path);
  }
  if (magic != kDecodeReplayMagic || version != kDecodeReplayVersion) {
    throw std::runtime_error("Invalid decode replay dump format: " + path);
  }

  dump.response.resize(response_count);
  dump.aux.coeff.resize(coeff_count);
  dump.aux.masks.resize(mask_count);

  in.read(reinterpret_cast<char*>(dump.response.data()),
          static_cast<std::streamsize>(dump.response.size() *
                                       sizeof(uint32_t)));
  in.read(reinterpret_cast<char*>(dump.aux.coeff.data()),
          static_cast<std::streamsize>(dump.aux.coeff.size() *
                                       sizeof(uint32_t)));
  in.read(reinterpret_cast<char*>(dump.aux.masks.data()),
          static_cast<std::streamsize>(dump.aux.masks.size() *
                                       sizeof(uint32_t)));
  if (!in) {
    throw std::runtime_error("Failed reading decode replay dump payload: " +
                             path);
  }
  return dump;
}

void SaveBuildState(const std::string& path, const BuildState& state) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open state file: " + path);
  }

  out.write(reinterpret_cast<const char*>(&state.seed), sizeof(state.seed));
  out.write(reinterpret_cast<const char*>(&state.p), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.m), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.n), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.l), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.k_crypto), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.s), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.b), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.K), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.D), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.M_max), sizeof(uint32_t));

  out.write(reinterpret_cast<const char*>(state.cluster_sizes.data()),
            state.K * sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(state.id_map_flat.data()),
            static_cast<size_t>(state.K) * state.M_max * sizeof(int32_t));
  out.write(reinterpret_cast<const char*>(state.centroids.data()),
            static_cast<size_t>(state.K) * state.D * sizeof(float));
  const uint32_t optional_magic = kBuildStateOptionalMagic;
  const uint32_t protocol = static_cast<uint32_t>(state.protocol);
  out.write(reinterpret_cast<const char*>(&optional_magic), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&protocol), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_B), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_l), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_k_crypto), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_n), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_s), sizeof(uint32_t));
  out.write(reinterpret_cast<const char*>(&state.chunk_b), sizeof(uint32_t));
  if (!out) {
    throw std::runtime_error("Failed writing state file: " + path);
  }
}

BuildState LoadBuildState(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open state file: " + path);
  }

  BuildState state;
  in.read(reinterpret_cast<char*>(&state.seed), sizeof(state.seed));
  in.read(reinterpret_cast<char*>(&state.p), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.m), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.n), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.l), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.k_crypto), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.s), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.b), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.K), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.D), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.M_max), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed reading state header: " + path);
  }

  state.cluster_sizes.resize(state.K);
  in.read(reinterpret_cast<char*>(state.cluster_sizes.data()),
          state.K * sizeof(uint32_t));

  state.id_map_flat.resize(static_cast<size_t>(state.K) * state.M_max);
  in.read(reinterpret_cast<char*>(state.id_map_flat.data()),
          state.id_map_flat.size() * sizeof(int32_t));

  state.centroids.resize(static_cast<size_t>(state.K) * state.D);
  in.read(reinterpret_cast<char*>(state.centroids.data()),
          state.centroids.size() * sizeof(float));
  if (!in) {
    throw std::runtime_error("Failed reading state payload: " + path);
  }

  uint32_t optional_magic = 0;
  in.read(reinterpret_cast<char*>(&optional_magic), sizeof(uint32_t));
  if (!in) {
    if (in.eof() && in.gcount() == 0) {
      in.clear();
      return state;
    }
    throw std::runtime_error("Failed reading optional state header: " + path);
  }
  if (optional_magic != kBuildStateOptionalMagic) {
    throw std::runtime_error("Invalid optional state header in " + path);
  }

  uint32_t protocol = 0;
  in.read(reinterpret_cast<char*>(&protocol), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_B), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_l), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_k_crypto), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_n), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_s), sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(&state.chunk_b), sizeof(uint32_t));
  if (!in) {
    throw std::runtime_error("Failed reading optional state payload: " + path);
  }
  if (protocol == static_cast<uint32_t>(BuildState::Protocol::kChunked)) {
    state.protocol = BuildState::Protocol::kChunked;
  } else if (protocol == static_cast<uint32_t>(BuildState::Protocol::kUnchunked)) {
    state.protocol = BuildState::Protocol::kUnchunked;
  } else {
    throw std::runtime_error("Unknown BuildState protocol in " + path);
  }

  return state;
}

void SaveMatrixPayload(const std::string& path, const emvp::Matrix& payload) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open payload matrix file: " + path);
  }

  out.write(reinterpret_cast<const char*>(&payload.rows), sizeof(payload.rows));
  out.write(reinterpret_cast<const char*>(&payload.cols), sizeof(payload.cols));
  out.write(reinterpret_cast<const char*>(payload.data.data()),
            static_cast<std::streamsize>(payload.data.size() *
                                         sizeof(uint32_t)));
  if (!out) {
    throw std::runtime_error("Failed writing payload matrix file: " + path);
  }
}

emvp::Matrix LoadMatrixPayload(const std::string& path,
                               uint32_t expected_rows,
                               uint32_t expected_cols) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open payload matrix file: " + path);
  }

  uint32_t rows = 0;
  uint32_t cols = 0;
  in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
  in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
  if (!in) {
    throw std::runtime_error("Failed reading payload matrix header: " + path);
  }
  if (rows != expected_rows || cols != expected_cols) {
    throw std::runtime_error("Payload matrix shape mismatch in " + path);
  }

  emvp::Matrix payload(rows, cols);
  in.read(reinterpret_cast<char*>(payload.data.data()),
          static_cast<std::streamsize>(payload.data.size() *
                                       sizeof(uint32_t)));
  if (!in) {
    throw std::runtime_error("Failed reading payload matrix payload: " + path);
  }
  return payload;
}

Meta BuildMetaFromState(const BuildState& state) {
  Meta meta;
  meta.m = state.m;
  meta.n = state.n;
  meta.s = state.s;
  meta.b = state.b;
  meta.p = state.p;
  meta.K = state.K;
  meta.D = state.D;
  meta.l = state.l;
  meta.k_crypto = state.k_crypto;
  return meta;
}

emvp::SlsnParams SlsnParamsFromState(const BuildState& state) {
  emvp::SlsnParams params(state.p);
  params.m = state.m;
  params.n = state.n;
  params.l = state.l;
  params.k = state.k_crypto;
  params.s = state.s;
  params.b = state.b;
  return params;
}

}  // namespace IMPRESS
