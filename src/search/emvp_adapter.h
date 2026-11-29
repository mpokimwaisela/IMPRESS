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

struct ChunkedRingConfig {
  uint32_t p = 0;
  uint32_t B = 0;
  double security_bits = 128.0;
  double expansion = 1.25;
};

uint32_t PickChunkB(uint32_t p, uint32_t D, uint32_t K, uint32_t M_max,
                    double security_bits = 128.0,
                    double expansion = 1.25);

class ChunkedRingMVP {
 public:
  ChunkedRingMVP(const ChunkedRingConfig& cfg,
                 uint32_t M_max, uint32_t K, uint32_t D);

  emvp::SecretKey KeyGen(const emvp::Key128& key);

  void Encode(MatrixData&& matrix, emvp::SecretKey& sk);

  std::pair<emvp::SlsnQuery, emvp::SlsnAux> CombinedQuery(
      const std::vector<uint32_t>& q_fp, int cluster_id, int dim,
      emvp::SecretKey& sk) const;

  std::pair<emvp::SlsnQuery, std::vector<emvp::SlsnAux>> CombinedQueryPerChunk(
      const std::vector<uint32_t>& q_fp, const std::vector<int>& slot_per_chunk,
      int dim, emvp::SecretKey& sk) const;

  std::vector<uint32_t> Answer(const emvp::SlsnQuery& combined_cq) const;

  std::vector<uint32_t> Decode(const std::vector<uint32_t>& full_response,
                                int cluster_id,
                                const emvp::SlsnAux& aux,
                                const emvp::SecretKey& sk) const;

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
  std::unique_ptr<emvp::RingSlsnMVP> ring_;
  std::unique_ptr<emvp::SlsnMVP> combined_;
  emvp::Matrix combined_payload_;
};

}
