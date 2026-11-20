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

class RingSlsnMVP {
 public:
  explicit RingSlsnMVP(SlsnParams params);

  // The TDM (secret masks) of a 128-bit key; see RandomKey128().
  SecretKey KeyGen(const Key128& key) const;

  // Encodes `input` (m x l) into `block_row_major_out` (s blocks of m x b)
  // and adds the TDM mask for `slice_num`. Use the same slice number when
  // building queries against this payload.
  void EncodeWithTdmSliceInto(SecretKey& sk, const Matrix& input,
                              int64_t slice_num,
                              uint32_t* block_row_major_out) const;

  std::pair<SlsnQuery, SlsnAux> Query(SecretKey& sk,
                                      const std::vector<uint32_t>& vec,
                                      int64_t slice_num = 0) const;

  std::pair<SlsnQuery, SlsnAux> QueryWithRandomness(
      SecretKey& sk,
      const std::vector<uint32_t>& vec,
      const std::vector<uint32_t>& nullspace_coeff,
      const std::vector<uint32_t>& coeff,
      int64_t slice_num = 0) const;

  // QueryWithRandomness in steps, so a caller can batch the TDM mask tasks of
  // many slices: the unscaled query vector (n entries; its masks come from
  // sk.tdm), then the per-block secret scaling, applied after the masks.
  std::vector<uint32_t> BuildQueryVector(
      const std::vector<uint32_t>& vec,
      const std::vector<uint32_t>& nullspace_coeff) const;
  void ScaleQueryBlocks(std::vector<uint32_t>& query_vector,
                        const std::vector<uint32_t>& coeff) const;

  std::vector<uint32_t> Answer(const Matrix& encoded_matrix,
                               const SlsnQuery& client_query) const;

  std::vector<uint32_t> Decode(const SecretKey& sk,
                               const std::vector<uint32_t>& response,
                               const SlsnAux& aux) const;

 private:
  SlsnMVP slsn_;
  linear_code::EvaluationCode encoder_;
};

}  // namespace emvp

#endif  // EMVP_RING_SLSN_MVP_H_
