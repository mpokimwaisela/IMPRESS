#ifndef EMVP_EVALUATION_CODE_H_
#define EMVP_EVALUATION_CODE_H_

#include <cstdint>
#include <vector>

#include "field.h"

namespace emvp {
namespace linear_code {

// Vandermonde / NTT based evaluation code. Plays the same role as the
// random-linear-code dual/RLC matrices, but implicit: instead of materializing
// an L x K matrix, encoding is performed via an NTT of size
// n = next_pow2(max(L, K)). Requires that n divides (p - 1).
class EvaluationCode {
 public:
  EvaluationCode() = default;
  EvaluationCode(uint32_t k, uint32_t l, const PrimeField& field);

  uint32_t K() const { return k_; }
  uint32_t L() const { return l_; }
  uint32_t N() const { return n_; }
  uint32_t Mod() const { return p_; }
  uint32_t Omega() const { return omega_; }

  // In-place NTT of a length-n buffer. Caller is responsible for zero-padding.
  void TransformInPlace(uint32_t* buf) const;

  // Dual code: NTT(message padded to n), then take the first K entries and
  // negate them. `message` has length L; `out` must have capacity >= K.
  std::vector<uint32_t> EncodeDual(const uint32_t* message) const;

  // LSN code: NTT(message padded to n), then take the first L entries.
  // `message` has length K.
  std::vector<uint32_t> EncodeLSN(const uint32_t* message) const;

 private:
  uint32_t k_ = 0;
  uint32_t l_ = 0;
  uint32_t p_ = 0;
  uint32_t n_ = 0;
  uint32_t omega_ = 0;
};

}  // namespace linear_code
}  // namespace emvp

#endif  // EMVP_EVALUATION_CODE_H_
