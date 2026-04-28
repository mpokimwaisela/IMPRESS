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

  std::pair<SlsnQuery, SlsnAux> Query(SecretKey& sk,
                                      const std::vector<uint32_t>& vec) const;
  std::pair<std::vector<SlsnQuery>, std::vector<SlsnAux>> QueryBatch(
      SecretKey& sk,
      const std::vector<std::vector<uint32_t>>& vecs) const;

  std::vector<uint32_t> Answer(const Matrix& encoded_matrix,
                               const SlsnQuery& client_query) const;
  void AnswerBatch(const Matrix& encoded_matrix,
                   const uint32_t* query_batch,
                   uint32_t query_count,
                   uint32_t* out_batch) const;

  std::vector<uint32_t> Decode(const SecretKey& sk,
                               const std::vector<uint32_t>& response,
                               const SlsnAux& aux) const;
  void DecodeBatch(const SecretKey& sk,
                   const uint32_t* response_batch,
                   uint32_t query_count,
                   size_t response_stride,
                   const std::vector<SlsnAux>& aux_list,
                   uint32_t* out_batch) const;

  const SlsnParams& Params() const;

 private:
  SlsnMVP slsn_;
  linear_code::EvaluationCode encoder_;
};

}  // namespace emvp

#endif  // EMVP_RING_SLSN_MVP_H_
