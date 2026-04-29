#include "emvp_adapter.h"

#include <algorithm>
#include <cstring>
#include <ostream>
#include <stdexcept>
#include <utility>

namespace IMPRESS {

emvp::SlsnParams MakeSlsnParams(uint32_t p,
                                const emvp::SlsnDerivedParams& derived) {
  emvp::SlsnParams params(p);
  params.s = derived.s;
  params.b = derived.b;
  params.k = derived.k;
  params.l = derived.l;
  params.n = derived.n;
  params.m = derived.m;
  return params;
}

emvp::Matrix BuildPlaintextMatrix(MatrixData&& matrix,
                                  uint32_t derived_l) {
  const uint32_t kd = matrix.K * matrix.D;
  if (derived_l < kd) {
    throw std::invalid_argument("derived_l must be at least K*D");
  }

  if (derived_l == kd) {
    return emvp::Matrix(matrix.M_max, derived_l,
                        std::move(matrix.matrix_data));
  }

  emvp::Matrix plaintext(matrix.M_max, derived_l);
  for (uint32_t row = 0; row < matrix.M_max; ++row) {
    const size_t src = static_cast<size_t>(row) * kd;
    const size_t dst = static_cast<size_t>(row) * derived_l;
    std::memcpy(plaintext.data.data() + dst,
                matrix.matrix_data.data() + src,
                static_cast<size_t>(kd) * sizeof(uint32_t));
  }
  return plaintext;
}

void PrintSizeExpansion(std::ostream& out,
                        int n_samples,
                        int dim,
                        uint32_t kd,
                        uint32_t m_max,
                        const emvp::Matrix& payload) {
  const double mib = 1024.0 * 1024.0;
  const double raw_bytes = static_cast<double>(n_samples) * dim * 4.0;
  const double padded_bytes =
      static_cast<double>(m_max) * static_cast<double>(kd) * 4.0;
  const double payload_bytes =
      static_cast<double>(payload.rows) * static_cast<double>(payload.cols) *
      4.0;

  out << "\n=== SIZE EXPANSION ===\n"
      << "Raw corpus          : " << n_samples << " x " << dim
      << " f32 = " << raw_bytes / mib << " MiB\n"
      << "Padded plaintext    : " << m_max << " x " << kd
      << " u32 = " << padded_bytes / mib << " MiB";
  if (raw_bytes > 0.0) {
    out << "  (x" << padded_bytes / raw_bytes << " vs raw)";
  }
  out << "\nMatrix payload      : " << payload.rows << " x "
      << payload.cols << " u32 = " << payload_bytes / mib << " MiB";
  if (padded_bytes > 0.0) {
    out << "  (x" << payload_bytes / padded_bytes << " EMVP overhead";
    if (raw_bytes > 0.0) {
      out << ", x" << payload_bytes / raw_bytes << " vs raw";
    }
    out << ")";
  }
  out << "\n\n";
}

// -----------------------------------------------------------------------------
// PickChunkB
// -----------------------------------------------------------------------------

namespace {

inline uint32_t NextPow2(uint32_t n) {
  uint32_t p = 1u;
  while (p < n) p <<= 1;
  return p;
}

inline uint32_t PrevPow2(uint32_t n) {
  if (n == 0u) return 0u;
  uint32_t p = 1u;
  while ((p << 1) <= n) p <<= 1;
  return p;
}

inline uint32_t LargestPow2Dividing(uint32_t n) {
  if (n == 0u) return 0u;
  uint32_t p = 1u;
  while ((n & 1u) == 0u) {
    p <<= 1;
    n >>= 1u;
  }
  return p;
}

}  // namespace

uint32_t PickChunkB(uint32_t p, uint32_t D, uint32_t K, uint32_t M_max,
                    double security_bits, double expansion) {
  if (p < 3u) {
    throw std::invalid_argument("PickChunkB: p must be >= 3");
  }
  if (D == 0u || K == 0u || M_max == 0u) {
    throw std::invalid_argument("PickChunkB: D, K, M_max must all be > 0");
  }

  const uint32_t max_pow2 = LargestPow2Dividing(p - 1u);
  const uint32_t cap = PrevPow2(K);

  for (uint32_t B = cap; B >= 1u; B >>= 1) {
    const uint32_t L_chunk = B * D;
    const auto derived =
        emvp::GetSlsnParams(security_bits, expansion, L_chunk, M_max);
    const uint32_t lk_max = std::max(derived.l, derived.k);
    const uint32_t need = NextPow2(lk_max);
    if (need <= max_pow2) {
      return B;
    }
    if (B == 1u) break;
  }
  throw std::runtime_error(
      "PickChunkB: no power-of-2 B in [1, prev_pow2(K)] satisfies the EMVP "
      "NTT divisibility for this (p, D)");
}

// -----------------------------------------------------------------------------
// ChunkedRingMVP
// -----------------------------------------------------------------------------

ChunkedRingMVP::ChunkedRingMVP(const ChunkedRingConfig& cfg,
                               uint32_t M_max, uint32_t K, uint32_t D)
    : cfg_(cfg),
      M_max_(M_max),
      K_(K),
      D_(D),
      B_(cfg.B),
      chunk_params_(cfg.p),
      combined_params_(cfg.p) {
  if (cfg.p < 2u) {
    throw std::invalid_argument("ChunkedRingMVP: prime p must be >= 2");
  }
  if (B_ == 0u) {
    throw std::invalid_argument("ChunkedRingMVP: B (clusters per chunk) must be > 0");
  }
  if (M_max_ == 0u || K_ == 0u || D_ == 0u) {
    throw std::invalid_argument("ChunkedRingMVP: M_max, K, D must all be > 0");
  }

  num_chunks_ = (K_ + B_ - 1u) / B_;
  const uint32_t L_chunk = B_ * D_;

  chunk_derived_ = emvp::GetSlsnParams(cfg_.security_bits, cfg_.expansion,
                                       L_chunk, M_max_);

  chunk_params_.s = chunk_derived_.s;
  chunk_params_.b = chunk_derived_.b;
  chunk_params_.k = chunk_derived_.k;
  chunk_params_.l = chunk_derived_.l;
  chunk_params_.n = chunk_derived_.n;
  chunk_params_.m = chunk_derived_.m;

  // Combined params: same m / b / p, scale n and s by num_chunks. l/k are
  // unused at the Answer stage so we leave them at chunk-sized values.
  combined_params_.m = chunk_params_.m;
  combined_params_.b = chunk_params_.b;
  combined_params_.s = chunk_params_.s * num_chunks_;
  combined_params_.n = chunk_params_.n * num_chunks_;
  combined_params_.l = chunk_params_.l;
  combined_params_.k = chunk_params_.k;

  ring_ = std::make_unique<emvp::RingSlsnMVP>(chunk_params_);
  combined_ = std::make_unique<emvp::SlsnMVP>(combined_params_);
}

const emvp::SlsnParams& ChunkedRingMVP::ChunkParams() const {
  return chunk_params_;
}

emvp::SecretKey ChunkedRingMVP::KeyGen(int64_t seed) {
  return ring_->KeyGen(seed);
}

void ChunkedRingMVP::Encode(MatrixData&& matrix, emvp::SecretKey& sk) {
  if (matrix.M_max != M_max_ || matrix.K != K_ || matrix.D != D_) {
    throw std::invalid_argument(
        "ChunkedRingMVP::Encode: MatrixData shape mismatch");
  }

  const uint32_t m = chunk_params_.m;
  const uint32_t L_pad = chunk_derived_.l;    // padded plaintext width
  const uint32_t n_chunk = chunk_params_.n;
  const uint32_t n_combined = combined_params_.n;

  // The encoded matrix is laid out block-row-major
  // (out[blk * m * b + row * b + col]). Within one chunk that's
  // m * n_chunk uint32s. Concatenating num_chunks of those end-to-end
  // already produces the combined block-row-major layout we need:
  // chunk b's blocks are at combined block indices [b*s_chunk, (b+1)*s_chunk).
  combined_payload_ = emvp::Matrix(m, n_combined);
  const size_t per_chunk_data =
      static_cast<size_t>(m) * static_cast<size_t>(n_chunk);

  // chunk_plain is m × chunk_derived_.l (the EMVP-required plaintext width).
  // Live columns occupy [0, B*D); the rest is zero padding.
  emvp::Matrix chunk_plain(m, L_pad);

  // Per-chunk fresh TDM mask. Each chunk uses TDM slice b: the master seeds
  // (SeedL/PL/C/PR/R) are shifted by b * kSliceSeedShift before the per-block
  // offset is added in. Generate adds the shift to the master seeds before
  // the per-block offset; Evaluation adds the shift to the per-block offset
  // (add_on_seed). Since CirculantMatrixMul and CirculantVectorMulRaw both
  // compute conv with the same poly sampled from `seed_X + per_block_offset
  // + b*shift`, the two paths agree by commutativity.
  for (uint32_t b = 0; b < num_chunks_; ++b) {
    const uint32_t cluster_first = b * B_;
    const uint32_t cluster_last = std::min(cluster_first + B_, K_);
    const uint32_t clusters_in_chunk = cluster_last - cluster_first;
    const uint32_t cols_real = clusters_in_chunk * D_;

    // Copy the live cluster columns row-by-row; pad the tail with 0
    // (both per-chunk slack and the GetSlsnParams expansion padding).
    const uint32_t kd = matrix.K * matrix.D;
    for (uint32_t row = 0; row < m; ++row) {
      const size_t src_off =
          static_cast<size_t>(row) * kd + static_cast<size_t>(cluster_first) * D_;
      const size_t dst_off = static_cast<size_t>(row) * L_pad;
      std::memcpy(chunk_plain.data.data() + dst_off,
                  matrix.matrix_data.data() + src_off,
                  static_cast<size_t>(cols_real) * sizeof(uint32_t));
      if (cols_real < L_pad) {
        std::memset(chunk_plain.data.data() + dst_off + cols_real, 0,
                    static_cast<size_t>(L_pad - cols_real) *
                        sizeof(uint32_t));
      }
    }

    std::vector<uint32_t> mask =
        sk.tdm.GenerateFlattenedTrapDooredMatrixPerSlice(
            static_cast<int64_t>(b));

    emvp::Matrix encoded = ring_->Encode(sk, chunk_plain, mask);

    std::memcpy(combined_payload_.data.data() + b * per_chunk_data,
                encoded.data.data(),
                per_chunk_data * sizeof(uint32_t));
  }

  // Free the source matrix.
  matrix = MatrixData{};
}

std::pair<emvp::SlsnQuery, emvp::SlsnAux> ChunkedRingMVP::CombinedQuery(
    const std::vector<uint32_t>& q_fp, int cluster_id, int dim,
    emvp::SecretKey& sk) const {
  if (cluster_id < 0 || static_cast<uint32_t>(cluster_id) >= K_) {
    throw std::out_of_range("ChunkedRingMVP::CombinedQuery: cluster_id out of range");
  }
  if (static_cast<uint32_t>(dim) != D_) {
    throw std::invalid_argument("ChunkedRingMVP::CombinedQuery: dim mismatch");
  }

  const uint32_t target_chunk = ClusterToChunk(cluster_id);
  const uint32_t local_idx = ClusterToLocalIdx(cluster_id);

  emvp::SlsnQuery combined_cq;
  combined_cq.vec.resize(combined_params_.n);

  std::vector<std::vector<uint32_t>> nullspace_coeffs(num_chunks_);
  std::vector<std::vector<uint32_t>> coeffs(num_chunks_);
  for (uint32_t chunk = 0; chunk < num_chunks_; ++chunk) {
    nullspace_coeffs[chunk] = chunk_params_.field.SampleVector(chunk_params_.k);
    coeffs[chunk] = chunk_params_.field.SampleInvertibleVec(chunk_params_.s);
  }

  std::vector<emvp::SlsnAux> aux_by_chunk(num_chunks_);

  std::vector<uint32_t> zero_chunk(chunk_derived_.l, 0);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if(num_chunks_ > 1)
#endif
  for (uint32_t chunk = 0; chunk < num_chunks_; ++chunk) {
    std::vector<uint32_t> extended;
    if (chunk == target_chunk) {
      extended = BuildExtendedQuery(q_fp, static_cast<int>(local_idx), dim,
                                    chunk_derived_.l);
    } else {
      extended = zero_chunk;
    }

    auto [chunk_cq, chunk_aux] =
        ring_->QueryWithRandomness(sk, extended,
                                   nullspace_coeffs[chunk],
                                   coeffs[chunk],
                                   static_cast<int64_t>(chunk));
    std::memcpy(combined_cq.vec.data() +
                    static_cast<size_t>(chunk) * chunk_params_.n,
                chunk_cq.vec.data(),
                static_cast<size_t>(chunk_params_.n) * sizeof(uint32_t));
    aux_by_chunk[chunk] = std::move(chunk_aux);
  }

  return {std::move(combined_cq), std::move(aux_by_chunk[target_chunk])};
}

std::vector<uint32_t> ChunkedRingMVP::Answer(
    const emvp::SlsnQuery& combined_cq) const {
  if (combined_cq.vec.size() < combined_params_.n) {
    throw std::invalid_argument(
        "ChunkedRingMVP::Answer: cq vector shorter than combined n");
  }
  return combined_->Answer(combined_payload_, combined_cq);
}

std::vector<uint32_t> ChunkedRingMVP::Decode(
    const std::vector<uint32_t>& full_response,
    int cluster_id,
    const emvp::SlsnAux& aux,
    const emvp::SecretKey& sk) const {
  if (cluster_id < 0 || static_cast<uint32_t>(cluster_id) >= K_) {
    throw std::out_of_range("ChunkedRingMVP::Decode: cluster_id out of range");
  }
  const uint32_t chunk_idx = ClusterToChunk(cluster_id);
  const size_t per_chunk_resp =
      static_cast<size_t>(chunk_params_.s) * chunk_params_.m;
  const size_t expected_len =
      static_cast<size_t>(num_chunks_) * per_chunk_resp;
  if (full_response.size() < expected_len) {
    throw std::invalid_argument(
        "ChunkedRingMVP::Decode: response too short");
  }
  const auto begin = full_response.begin() +
                     static_cast<ptrdiff_t>(chunk_idx * per_chunk_resp);
  std::vector<uint32_t> slice(begin, begin + per_chunk_resp);
  return ring_->Decode(sk, slice, aux);
}

}  // namespace IMPRESS
