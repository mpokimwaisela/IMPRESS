#ifndef EMVP_CC_FIELD_H_
#define EMVP_CC_FIELD_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace emvpcc {

class PrimeField {
 public:
  explicit PrimeField(uint32_t p);

  uint32_t Add(uint32_t a, uint32_t b) const;
  uint32_t Mul(uint32_t a, uint32_t b) const;
  uint32_t Sub(uint32_t a, uint32_t b) const;
  uint32_t Neg(uint32_t a) const;
  uint32_t Inv(uint32_t a) const;

  uint32_t Mod() const;
  uint32_t GetChar() const;

  void AddVectors(std::vector<uint32_t>& r, size_t ro,
                  const std::vector<uint32_t>& a, size_t ao,
                  const std::vector<uint32_t>& b, size_t bo,
                  size_t length) const;

  void MulVector(std::vector<uint32_t>& r, size_t ro,
                 const std::vector<uint32_t>& a, size_t ao,
                 uint32_t b, size_t length) const;

  void SubVectors(std::vector<uint32_t>& r, size_t ro,
                  const std::vector<uint32_t>& a, size_t ao,
                  const std::vector<uint32_t>& b, size_t bo,
                  size_t length) const;

  void NegVector(std::vector<uint32_t>& r, size_t ro, size_t length) const;

  uint32_t SampleElement() const;
  std::vector<uint32_t> SampleVector(uint32_t n) const;
  std::vector<uint32_t> SampleInvertibleVec(uint32_t n) const;
  std::vector<uint32_t> InvertVector(const std::vector<uint32_t>& vec) const;

 private:
  uint32_t p_;
};

}  // namespace emvpcc

#endif  // EMVP_CC_FIELD_H_
