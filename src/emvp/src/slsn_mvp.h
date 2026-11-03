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
  TDM tdm;
};

// Server-side half of the SLSN MVP protocol: the blocked mat-vec Answer and
// the client-side Decode that only needs the per-block coefficients and TDM
// masks. Key generation, encoding and query construction live in RingSlsnMVP.
class SlsnMVP {
 public:
  explicit SlsnMVP(SlsnParams params);

  std::vector<uint32_t> Answer(const Matrix& encoded_matrix,
                               const SlsnQuery& client_query) const;

  std::vector<uint32_t> Decode(const SecretKey& sk,
                               const std::vector<uint32_t>& response,
                               const SlsnAux& aux) const;

  const SlsnParams& Params() const;

 private:
  SlsnParams params_;
};

}  // namespace emvp

#endif  // EMVP_SLSN_MVP_H_
