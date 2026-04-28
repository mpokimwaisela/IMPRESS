#ifndef EMVP_SLSN_MVP_H_
#define EMVP_SLSN_MVP_H_

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "internal/field.h"
#include "mvp/matrix.h"
#include "internal/tdm.h"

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

struct SlsnAux {
  std::vector<uint32_t> coeff;
  std::vector<uint32_t> masks;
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
  SlsnParams params_;
};

}  // namespace emvp

#endif  // EMVP_SLSN_MVP_H_
