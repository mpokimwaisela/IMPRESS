// Chunked round-trip correctness test for ChunkedRingMVP.
//
// Builds small synthetic MatrixData with various chunking configurations
// under p = 65537, runs Encode/Query/Answer/Decode through the wrapper, and
// compares the decoded scores against a direct cleartext mat-vec.

#include "emvp_adapter.h"
#include "matrix_builder.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kP = 65537u;          // Fermat prime

struct Shape {
  uint32_t M_max;
  uint32_t K;
  uint32_t D;
  uint32_t B;       // clusters per chunk
  uint64_t seed;
};

IMPRESS::MatrixData MakeRandomMatrix(const Shape& sh) {
  std::mt19937_64 rng(sh.seed);
  std::uniform_int_distribution<uint32_t> dist(0u, kP - 1u);

  IMPRESS::MatrixData m;
  m.M_max = sh.M_max;
  m.K = sh.K;
  m.D = sh.D;
  m.cluster_sizes.assign(sh.K, sh.M_max);
  m.effective_sizes.assign(sh.K, sh.M_max);
  m.id_map_flat.assign(static_cast<size_t>(sh.K) * sh.M_max, -1);
  m.matrix_data.assign(
      static_cast<size_t>(sh.M_max) * sh.K * sh.D, 0u);
  for (auto& v : m.matrix_data) v = dist(rng);
  return m;
}

std::vector<uint32_t> RandomQueryFp(uint32_t dim, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<uint32_t> dist(0u, kP - 1u);
  std::vector<uint32_t> q(dim);
  for (auto& v : q) v = dist(rng);
  return q;
}

std::vector<uint32_t> CleartextMatVec(const IMPRESS::MatrixData& m,
                                      const std::vector<uint32_t>& q,
                                      uint32_t cluster_id) {
  const uint32_t kd = m.K * m.D;
  std::vector<uint32_t> out(m.M_max, 0u);
  for (uint32_t row = 0; row < m.M_max; ++row) {
    uint64_t acc = 0u;
    const uint32_t col0 = cluster_id * m.D;
    for (uint32_t j = 0; j < m.D; ++j) {
      const uint32_t mij =
          m.matrix_data[static_cast<size_t>(row) * kd + col0 + j];
      acc += static_cast<uint64_t>(mij) * q[j];
    }
    out[row] = static_cast<uint32_t>(acc % kP);
  }
  return out;
}

bool RunCase(const Shape& sh, const std::string& label) {
  IMPRESS::MatrixData matrix = MakeRandomMatrix(sh);
  IMPRESS::MatrixData ref = matrix;  // for cleartext comparison

  IMPRESS::ChunkedRingConfig cfg;
  cfg.p = kP;
  cfg.B = sh.B;

  IMPRESS::ChunkedRingMVP cmvp(cfg, sh.M_max, sh.K, sh.D);

  emvp::SecretKey sk = cmvp.KeyGen(/*seed=*/static_cast<int64_t>(sh.seed));
  cmvp.Encode(std::move(matrix), sk);

  for (uint32_t c = 0; c < sh.K; ++c) {
    auto q_fp = RandomQueryFp(sh.D, sh.seed * 31u + c);
    auto [cq, aux] = cmvp.CombinedQuery(q_fp, static_cast<int>(c),
                                        static_cast<int>(sh.D), sk);
    auto response = cmvp.Answer(cq);
    auto decoded = cmvp.Decode(response, static_cast<int>(c), aux, sk);

    auto expected = CleartextMatVec(ref, q_fp, c);
    if (decoded.size() != expected.size()) {
      std::cerr << "[FAIL " << label << "] cluster=" << c
                << " size mismatch\n";
      return false;
    }
    for (uint32_t row = 0; row < sh.M_max; ++row) {
      if (decoded[row] != expected[row]) {
        std::cerr << "[FAIL " << label << "] cluster=" << c
                  << " row=" << row << " expected=" << expected[row]
                  << " got=" << decoded[row] << "\n";
        return false;
      }
    }
  }
  // One query selecting a cluster in every chunk (IVF placement), with some
  // chunks left as zero segments: each chunk's slice must decode to its own
  // cluster's scores.
  std::mt19937_64 rng(sh.seed ^ 0x5EED);
  for (int round = 0; round < 4; ++round) {
    std::vector<int> slots(cmvp.NumChunks(), -1);
    for (uint32_t chunk = 0; chunk < cmvp.NumChunks(); ++chunk) {
      const uint32_t in_chunk = std::min(sh.B, sh.K - chunk * sh.B);
      if (round == 0 || rng() % 4 != 0) {
        slots[chunk] = static_cast<int>(rng() % in_chunk);
      }
    }
    auto q_fp = RandomQueryFp(sh.D, sh.seed * 97u + round);
    auto [cq, aux] = cmvp.CombinedQueryPerChunk(q_fp, slots,
                                                static_cast<int>(sh.D), sk);
    auto response = cmvp.Answer(cq);
    for (uint32_t chunk = 0; chunk < cmvp.NumChunks(); ++chunk) {
      if (slots[chunk] < 0) continue;
      const uint32_t cluster = chunk * sh.B + static_cast<uint32_t>(slots[chunk]);
      auto decoded = cmvp.DecodeChunk(response, chunk, aux[chunk], sk);
      if (decoded != CleartextMatVec(ref, q_fp, cluster)) {
        std::cerr << "[FAIL " << label << "] per-chunk query, chunk=" << chunk
                  << " cluster=" << cluster << "\n";
        return false;
      }
    }
  }
  std::cout << "[PASS] " << label
            << " M=" << sh.M_max << " K=" << sh.K << " D=" << sh.D
            << " B=" << sh.B << " num_chunks=" << cmvp.NumChunks()
            << " chunk_n=" << cmvp.ChunkDerived().n << "\n";
  return true;
}

}  // namespace

int main() {
  const std::vector<std::pair<Shape, std::string>> cases = {
      {{32, 16,  8, 16, 0xC0FFEE},   "single-chunk"},          // num_chunks=1
      {{32, 16,  8,  8, 0xBEEF01},   "two-chunks-aligned"},    // num_chunks=2
      {{32, 17,  8,  8, 0xBEEF02},   "two-chunks-tail"},       // 17/8 → 3, last chunk has 1 cluster
      {{32, 12,  8,  4, 0xBEEF03},   "three-chunks-aligned"},  // num_chunks=3
      {{64,  8, 16,  4, 0xBEEF04},   "two-chunks-bigger-D"},   // num_chunks=2, D=16
  };
  for (const auto& [sh, label] : cases) {
    if (!RunCase(sh, label)) return 1;
  }
  std::cout << "All chunked correctness checks passed.\n";
  return 0;
}
