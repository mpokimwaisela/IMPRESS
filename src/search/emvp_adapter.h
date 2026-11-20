#pragma once

#include "matrix_builder.h"

#include "mvp/matrix.h"
#include "ring_slsn_mvp.h"
#include "slsn_mvp.h"
#include "utils.h"

#include <cstdint>
#include <iosfwd>
#include <memory>
#include <utility>
#include <vector>

namespace IMPRESS {

void PrintSizeExpansion(std::ostream& out,
                        int n_samples,
                        int dim,
                        uint32_t kd,
                        uint32_t m_max,
                        const emvp::Matrix& payload);

// -----------------------------------------------------------------------------
// ChunkedRingMVP
// -----------------------------------------------------------------------------
//
// Wrapper around RingSlsnMVP that lets you encrypt a wide IMPRESS matrix when
// `next_pow2(max(L, K)) | (p-1)` would otherwise force you onto a large prime.
// The matrix is split column-wise into `num_chunks = ceil(K / B)` chunks of
// `B` clusters each (last chunk zero-padded). Each chunk is encoded
// independently by an internal RingSlsnMVP at chunk-sized params (small `n`,
// NTT-friendly). Server-side `Answer` runs against a virtual combined payload
// of width `num_chunks * n_chunk` via an internal SlsnMVP — the Answer kernel
// is just blocked mod-p mat-vec and does not require `n_combined | (p-1)`.
//
// Oblivious-access property: the client sends one combined encrypted query with
// one chunk-sized segment per matrix chunk. The segment for the probed chunk
// encodes the query at the selected cluster offset; all other segments encode
// zero plaintext queries. The server runs one combined mat-vec and does not
// expand or replicate the query.
//
// Per-chunk fresh TDM mask is critical for security: reusing one mask across
// multiple Encodes leaks `code(plaintext_a) - code(plaintext_b)`. Each chunk
// is encoded with `RingSlsnMVP::EncodeWithTdmSliceInto(sk, ..., b, ...)`.
struct ChunkedRingConfig {
  uint32_t p = 0;                 // small prime, e.g. 65537
  uint32_t B = 0;                 // clusters per chunk
  double security_bits = 128.0;
  double expansion = 1.25;
};

// Pick the largest power-of-2 B such that the resulting chunk's EMVP
// parameters satisfy `next_pow2(max(derived.l, derived.k)) | (p-1)`. The
// search starts from prev_pow2(K) so we never produce a single oversized
// chunk that's mostly tail padding. Throws if no B in [1, prev_pow2(K)]
// fits (typically only when D itself exceeds the prime's NTT capacity).
uint32_t PickChunkB(uint32_t p, uint32_t D, uint32_t K, uint32_t M_max,
                    double security_bits = 128.0,
                    double expansion = 1.25);

class ChunkedRingMVP {
 public:
  ChunkedRingMVP(const ChunkedRingConfig& cfg,
                 uint32_t M_max, uint32_t K, uint32_t D);

  emvp::SecretKey KeyGen(const emvp::Key128& key);

  // Splits matrix into chunks and encodes each into the combined payload.
  // Consumes `matrix`; the original buffer is freed once chunks are encoded.
  void Encode(MatrixData&& matrix, emvp::SecretKey& sk);

  // Builds a full combined query of length `num_chunks * chunk_n`. The selected
  // chunk encodes q_fp at the cluster's local offset; all other chunks encode
  // zeros. The returned aux corresponds to the selected chunk only.
  std::pair<emvp::SlsnQuery, emvp::SlsnAux> CombinedQuery(
      const std::vector<uint32_t>& q_fp, int cluster_id, int dim,
      emvp::SecretKey& sk) const;

  // One combined query that selects a cluster in every chunk at once:
  // `slot_per_chunk[c]` is the local cluster index in chunk c, or -1 for a
  // zero segment. Returns the query and one aux per chunk (for DecodeChunk).
  // The server still runs a single Answer over the whole payload.
  std::pair<emvp::SlsnQuery, std::vector<emvp::SlsnAux>> CombinedQueryPerChunk(
      const std::vector<uint32_t>& q_fp, const std::vector<int>& slot_per_chunk,
      int dim, emvp::SecretKey& sk) const;

  // Runs one combined Answer over the whole payload; returns a vector of
  // length `num_chunks * s_chunk * m`. From the server's perspective this is
  // a single mat-vec of shape `m x n_combined`; the chunk structure is
  // invisible and the query is already combined by the client.
  std::vector<uint32_t> Answer(const emvp::SlsnQuery& combined_cq) const;

  // Slices the response for the chunk containing `cluster_id` and decodes it
  // with `aux`. Returns an `m_max`-long vector of Fp scores.
  std::vector<uint32_t> Decode(const std::vector<uint32_t>& full_response,
                                int cluster_id,
                                const emvp::SlsnAux& aux,
                                const emvp::SecretKey& sk) const;

  // Decodes chunk `chunk`'s slice of the response with that chunk's aux.
  std::vector<uint32_t> DecodeChunk(const std::vector<uint32_t>& full_response,
                                    uint32_t chunk,
                                    const emvp::SlsnAux& aux,
                                    const emvp::SecretKey& sk) const;

  uint32_t NumChunks() const { return num_chunks_; }
  uint32_t ChunksPerCluster() const { return B_; }
  uint32_t M() const { return M_max_; }
  const emvp::SlsnDerivedParams& ChunkDerived() const { return chunk_derived_; }
  const emvp::SlsnParams& ChunkParams() const;
  const emvp::Matrix& CombinedPayload() const { return combined_payload_; }

  uint32_t ClusterToChunk(int cluster_id) const {
    return static_cast<uint32_t>(cluster_id) / B_;
  }
  uint32_t ClusterToLocalIdx(int cluster_id) const {
    return static_cast<uint32_t>(cluster_id) % B_;
  }

 private:
  ChunkedRingConfig cfg_;
  uint32_t M_max_ = 0;
  uint32_t K_ = 0;
  uint32_t D_ = 0;
  uint32_t B_ = 0;
  uint32_t num_chunks_ = 0;
  emvp::SlsnDerivedParams chunk_derived_{};
  emvp::SlsnParams chunk_params_;
  emvp::SlsnParams combined_params_;
  std::unique_ptr<emvp::RingSlsnMVP> ring_;     // chunk-sized
  std::unique_ptr<emvp::SlsnMVP> combined_;     // combined-sized, no NTT
  emvp::Matrix combined_payload_;               // m × (num_chunks * n_chunk)
};

}  // namespace IMPRESS
