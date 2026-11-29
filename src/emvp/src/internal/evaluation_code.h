#ifndef EMVP_EVALUATION_CODE_H_
#define EMVP_EVALUATION_CODE_H_

#include <cstdint>
#include <vector>

#include "field.h"

namespace emvp {
namespace linear_code {

class EvaluationCode {
 public:
  EvaluationCode() = default;
  EvaluationCode(uint32_t k, uint32_t l, const PrimeField& field);

  uint32_t K() const { return k_; }
  uint32_t L() const { return l_; }
  uint32_t N() const { return n_; }
  uint32_t Mod() const { return p_; }
  uint32_t Omega() const { return omega_; }

  void TransformInPlace(uint32_t* buf) const;

  std::vector<uint32_t> EncodeDual(const uint32_t* message) const;

  std::vector<uint32_t> EncodeLSN(const uint32_t* message) const;

 private:
  uint32_t k_ = 0;
  uint32_t l_ = 0;
  uint32_t p_ = 0;
  uint32_t n_ = 0;
  uint32_t omega_ = 0;
};

}
}

#endif
