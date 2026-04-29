#ifndef EMVP_RING_SLSN_MVP_H_
#define EMVP_RING_SLSN_MVP_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "internal/evaluation_code.h"
#include "mvp/matrix.h"
#include "slsn_mvp.h"

namespace emvp {

// Ring / NTT-based SLSN variant. Same interface as SlsnMVP but replaces the
// L x K dual matrix with an implicit Vandermonde (NTT) evaluation code. This
// avoids materializing the L x K matrix, which is infeasible at large scale.
class RingSlsnMVP {
 public:
  explicit RingSlsnMVP(SlsnParams params);

  SecretKey KeyGen(int64_t seed) const;
  std::vector<uint32_t> GenerateTDM(SecretKey& sk) const;

  Matrix Encode(const SecretKey& sk, const Matrix& input,
                const std::vector<uint32_t>& mask) const;
  void EncodeInto(const SecretKey& sk, const Matrix& input,
                  const std::vector<uint32_t>& mask,
                  uint32_t* block_row_major_out) const;
  void EncodeWithTdmSliceInto(SecretKey& sk, const Matrix& input,
                              int64_t slice_num,
                              uint32_t* block_row_major_out) const;

  // slice_num selects which TDM slice's masks to put into the returned aux.
  // Default 0 matches the legacy single-payload path. For multi-payload
  // chunked encryption (each chunk encoded with a different TDM slice), the
  // caller passes the chunk index containing the target cluster so Decode
  // can peel off that chunk's masks.
  std::pair<SlsnQuery, SlsnAux> Query(SecretKey& sk,
                                      const std::vector<uint32_t>& vec,
                                      int64_t slice_num = 0) const;

  std::pair<SlsnQuery, SlsnAux> QueryWithRandomness(
      SecretKey& sk,
      const std::vector<uint32_t>& vec,
      const std::vector<uint32_t>& nullspace_coeff,
      const std::vector<uint32_t>& coeff,
      int64_t slice_num = 0) const;

  std::vector<uint32_t> Answer(const Matrix& encoded_matrix,
                               const SlsnQuery& client_query) const;

  std::vector<uint32_t> Decode(const SecretKey& sk,
                               const std::vector<uint32_t>& response,
                               const SlsnAux& aux) const;

  const SlsnParams& Params() const;

 private:
  SlsnMVP slsn_;
  linear_code::EvaluationCode encoder_;
};

}  // namespace emvp

#endif  // EMVP_RING_SLSN_MVP_H_
