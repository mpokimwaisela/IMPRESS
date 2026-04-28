#include "evaluation_code.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "NTT.h"

namespace emvp {
namespace linear_code {
namespace {

uint32_t NextPow2(uint32_t x) {
  if (x <= 1) return 1;
  uint32_t n = 1;
  while (n < x) n <<= 1;
  return n;
}

}  // namespace

EvaluationCode::EvaluationCode(uint32_t k, uint32_t l, const PrimeField& field)
    : k_(k), l_(l), p_(field.Mod()) {
  const uint32_t mx = std::max(k_, l_);
  n_ = NextPow2(mx);
  if (n_ == 0 || ((p_ - 1) % n_) != 0) {
    throw std::invalid_argument(
        "EvaluationCode: n = next_pow2(max(L,K)) must divide (p - 1)");
  }
  if (k_ > p_ - 1 || l_ > p_ - 1) {
    throw std::invalid_argument(
        "EvaluationCode: K and L must both be < p");
  }
  omega_ = NthRootOfUnity(p_, n_);
}

void EvaluationCode::TransformInPlace(uint32_t* buf) const {
  ntt(buf, n_, omega_, p_);
}

std::vector<uint32_t> EvaluationCode::EncodeDual(const uint32_t* message) const {
  std::vector<uint32_t> buf(n_, 0);
  std::memcpy(buf.data(), message, static_cast<size_t>(l_) * sizeof(uint32_t));
  TransformInPlace(buf.data());
  std::vector<uint32_t> out(k_);
  for (uint32_t i = 0; i < k_; ++i) {
    out[i] = (buf[i] == 0) ? 0u : (p_ - buf[i]);
  }
  return out;
}

std::vector<uint32_t> EvaluationCode::EncodeLSN(const uint32_t* message) const {
  std::vector<uint32_t> buf(n_, 0);
  std::memcpy(buf.data(), message, static_cast<size_t>(k_) * sizeof(uint32_t));
  TransformInPlace(buf.data());
  std::vector<uint32_t> out(l_);
  std::memcpy(out.data(), buf.data(), static_cast<size_t>(l_) * sizeof(uint32_t));
  return out;
}

}  // namespace linear_code
}  // namespace emvp
