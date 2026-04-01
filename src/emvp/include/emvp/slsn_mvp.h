#ifndef EMVP_SLSN_MVP_H_
#define EMVP_SLSN_MVP_H_

#include <chrono>
#include <cstdint>
#include <utility>
#include <vector>

#include "emvp/field.h"
#include "emvp/matrix.h"
#include "emvp/tdm.h"

namespace emvp {

struct SlsnParams {
  PrimeField field;
  uint32_t p = 0;
  uint32_t s = 0;
  uint32_t b = 0;
  uint32_t k = 0;
  uint32_t l = 0;
  uint32_t n = 0;
  uint32_t m = 0;

  explicit SlsnParams(uint32_t p_mod)
      : field(p_mod), p(p_mod) {}
};

struct SlsnQuery {
  std::vector<uint32_t> vec;
};

struct EncodeTiming {
  uint64_t rlc_prep_ns = 0;
  uint64_t identity_copy_ns = 0;
  uint64_t matmul_ns = 0;
  uint64_t add_mask_ns = 0;
  uint64_t transform_layout_ns = 0;
  uint64_t total_ns = 0;
};

struct QueryTiming {
  uint64_t dual_prep_ns = 0;
  uint64_t sample_nullspace_ns = 0;
  uint64_t dual_matvec_ns = 0;
  uint64_t embed_coeff_ns = 0;
  uint64_t add_plain_query_ns = 0;
  uint64_t eval_mask_ns = 0;
  uint64_t sample_scale_coeff_ns = 0;
  uint64_t scale_blocks_ns = 0;
  uint64_t total_ns = 0;
};

struct SlsnAux {
  std::vector<uint32_t> coeff;
  std::vector<uint32_t> masks;
  std::chrono::nanoseconds dur{0};
  QueryTiming timing;
};

struct SecretKey {
  int64_t linear_code_key = 0;
  int64_t tdm_key = 0;
  std::vector<uint32_t> pre_loaded_matrix;
  TDM tdm;
};

class SlsnMVP {
 public:
  explicit SlsnMVP(SlsnParams params);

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

  std::vector<uint32_t> Decode(const SecretKey& sk,
                               const std::vector<uint32_t>& response,
                               const SlsnAux& aux) const;

  EncodeTiming LastEncodeTiming() const;
  const SlsnParams& Params() const;

 private:
  SlsnParams params_;
  mutable EncodeTiming last_encode_timing_;
};

}  // namespace emvp

#endif  // EMVP_SLSN_MVP_H_
