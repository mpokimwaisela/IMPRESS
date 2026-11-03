#ifndef EMVP_FIELD_H_
#define EMVP_FIELD_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace emvp {

class PrimeField {
 public:
  explicit PrimeField(uint32_t p);

  uint32_t Sub(uint32_t a, uint32_t b) const;
  uint32_t Inv(uint32_t a) const;

  uint32_t Mod() const;

  void AddVectors(std::vector<uint32_t>& r, size_t ro,
                  const std::vector<uint32_t>& a, size_t ao,
                  const std::vector<uint32_t>& b, size_t bo,
                  size_t length) const;

  void MulVector(std::vector<uint32_t>& r, size_t ro,
                 const std::vector<uint32_t>& a, size_t ao,
                 uint32_t b, size_t length) const;

  std::vector<uint32_t> SampleVector(uint32_t n) const;
  std::vector<uint32_t> SampleInvertibleVec(uint32_t n) const;
  std::vector<uint32_t> InvertVector(const std::vector<uint32_t>& vec) const;

 private:
  uint32_t p_;
};

}  // namespace emvp

#endif  // EMVP_FIELD_H_
