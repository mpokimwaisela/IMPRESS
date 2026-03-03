#include "emvp_cc/field.h"

#include <cassert>
#include <limits>
#include <stdexcept>

#include "fields.h"
#include "rnd_api.h"

namespace emvpcc {

PrimeField::PrimeField(uint32_t p) : p_(p) {
  if (p_ == 0) {
    throw std::invalid_argument("PrimeField modulus must be non-zero");
  }
}

uint32_t PrimeField::Add(uint32_t a, uint32_t b) const {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) + b) % p_);
}

uint32_t PrimeField::Mul(uint32_t a, uint32_t b) const {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) % p_);
}

uint32_t PrimeField::Sub(uint32_t a, uint32_t b) const {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) + p_ - b) % p_);
}

uint32_t PrimeField::Neg(uint32_t a) const {
  return (p_ - a) % p_;
}

uint32_t PrimeField::Inv(uint32_t a) const {
  if (a == 0) {
    throw std::invalid_argument("Zero is not invertible");
  }

  int64_t t = 0;
  int64_t new_t = 1;
  int64_t r = static_cast<int64_t>(p_);
  int64_t new_r = static_cast<int64_t>(a);

  while (new_r != 0) {
    const int64_t q = r / new_r;

    const int64_t old_t = t;
    t = new_t;
    new_t = old_t - q * new_t;

    const int64_t old_r = r;
    r = new_r;
    new_r = old_r - q * new_r;
  }

  if (r > 1) {
    throw std::runtime_error("Element is not invertible");
  }

  if (t < 0) {
    t += static_cast<int64_t>(p_);
  }

  return static_cast<uint32_t>(t);
}

uint32_t PrimeField::Mod() const {
  return p_;
}

uint32_t PrimeField::GetChar() const {
  return p_;
}

void PrimeField::AddVectors(std::vector<uint32_t>& r, size_t ro,
                            const std::vector<uint32_t>& a, size_t ao,
                            const std::vector<uint32_t>& b, size_t bo,
                            size_t length) const {
  if (length == 0) {
    return;
  }
  assert(ro + length <= r.size());
  assert(ao + length <= a.size());
  assert(bo + length <= b.size());

  FieldAddVectors(r.data(), static_cast<uint64_t>(ro),
                  a.data(), static_cast<uint64_t>(ao),
                  b.data(), static_cast<uint64_t>(bo),
                  static_cast<uint64_t>(length), p_);
}

void PrimeField::MulVector(std::vector<uint32_t>& r, size_t ro,
                           const std::vector<uint32_t>& a, size_t ao,
                           uint32_t b, size_t length) const {
  if (length == 0) {
    return;
  }
  assert(ro + length <= r.size());
  assert(ao + length <= a.size());

  FieldMulVector(r.data(), static_cast<uint64_t>(ro),
                 a.data(), static_cast<uint64_t>(ao),
                 b, static_cast<uint64_t>(length), p_);
}

void PrimeField::SubVectors(std::vector<uint32_t>& r, size_t ro,
                            const std::vector<uint32_t>& a, size_t ao,
                            const std::vector<uint32_t>& b, size_t bo,
                            size_t length) const {
  if (length == 0) {
    return;
  }
  assert(ro + length <= r.size());
  assert(ao + length <= a.size());
  assert(bo + length <= b.size());

  FieldSubVectors(r.data(), static_cast<uint64_t>(ro),
                  a.data(), static_cast<uint64_t>(ao),
                  b.data(), static_cast<uint64_t>(bo),
                  static_cast<uint64_t>(length), p_);
}

void PrimeField::NegVector(std::vector<uint32_t>& r, size_t ro,
                           size_t length) const {
  if (length == 0) {
    return;
  }
  assert(ro + length <= r.size());

  FieldNegVector(r.data(), static_cast<uint64_t>(ro),
                 static_cast<uint64_t>(length), p_);
}

uint32_t PrimeField::SampleElement() const {
  uint32_t val;
  randomize_vector_with_modulus(&val, 1, p_);
  return val;
}

std::vector<uint32_t> PrimeField::SampleVector(uint32_t n) const {
  std::vector<uint32_t> vec(n);
  if (n > 0) {
    randomize_vector_with_modulus(vec.data(), n, p_);
  }
  return vec;
}

std::vector<uint32_t> PrimeField::SampleInvertibleVec(uint32_t n) const {
  std::vector<uint32_t> vec(n);
  if (n > 0) {
    randomize_vector_with_modulus(vec.data(), n, p_ - 1);
    for (uint32_t& v : vec) {
      v += 1;
    }
  }
  return vec;
}

std::vector<uint32_t> PrimeField::InvertVector(const std::vector<uint32_t>& vec) const {
  std::vector<uint32_t> inv(vec.size());
  for (size_t i = 0; i < vec.size(); ++i) {
    inv[i] = Inv(vec[i]);
  }
  return inv;
}

}  // namespace emvpcc
