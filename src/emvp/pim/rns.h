#ifndef EMVP_RNS_H_
#define EMVP_RNS_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace emvp {

struct RnsModulusInfo {
  uint8_t modulus;       
  uint8_t reserved0;     
  uint16_t barrett_mu;   
};

enum class RnsModuliMode {
  kPairwiseCoprime = 0,
  kPrime = 1,
};


class RnsBasis {
 public:
  static RnsBasis CreateDefault(uint32_t field_modulus, uint32_t dot_length);

  static RnsBasis CreateWithMode(uint32_t field_modulus, uint32_t dot_length,
                                  RnsModuliMode mode);

  // Basis for centered inputs: values encoded in [-(p-1)/2, (p-1)/2] (see
  // CenteredResidue), so a dot product of `dot_length` terms lies in [-B, B],
  // B = dot_length * ((p-1)/2)^2, and the moduli need only cover 2B + 1 (half
  // the unsigned range; sometimes one residue fewer). Before reconstructing,
  // add centered_offsets[i] (= B mod m_i) to residue i; the result is then
  // (sum + B) mod p, so subtract centered_offset_mod_p (= B mod p).
  static RnsBasis CreateCentered(uint32_t field_modulus, uint32_t dot_length);

  const std::vector<RnsModulusInfo>& Moduli() const { return metadata; }
  const std::vector<uint32_t>& PrefixModP() const { return prefix_mod_p; }
  const std::vector<uint32_t>& GarnerPairInverses() const {
    return garner_pair_inverses;
  }

  unsigned __int128 DynamicRange() const { return dynamic_range; }
  size_t NumModuli() const { return metadata.size(); }

  std::vector<RnsModulusInfo> metadata;
  std::vector<uint32_t> prefix_mod_p;
  std::vector<uint32_t> garner_pair_inverses;
  unsigned __int128 dynamic_range = 1u;

  bool centered = false;
  std::vector<uint8_t> centered_offsets;  // B mod m_i
  uint32_t centered_offset_mod_p = 0u;    // B mod p
};

// Residue mod m of the centered representative of v in F_p:
// v if v <= (p-1)/2, else v - p (negative).
inline uint8_t CenteredResidue(uint32_t v, uint32_t p, uint32_t m) {
  if (v <= (p - 1u) / 2u) return static_cast<uint8_t>(v % m);
  const uint32_t neg = (p - v) % m;  // |v - p| mod m
  return static_cast<uint8_t>(neg == 0u ? 0u : m - neg);
}


class RnsBasisBuilder {
 public:
  explicit RnsBasisBuilder(RnsModuliMode mode = RnsModuliMode::kPairwiseCoprime);

  RnsBasis Build(uint32_t field_modulus, uint32_t dot_length,
                 bool centered = false);

 private:
  RnsModuliMode mode_;

  std::vector<uint8_t> GetCandidates() const;

  // Modular inverse via extended GCD
  uint32_t ModInverse(uint32_t a, uint32_t mod) const;
};

// Reconstruct a scalar value from one RNS residue tuple.
uint32_t ReconstructRnsValue(const uint8_t* residues,
                             uint32_t stride,
                             const RnsBasis& basis,
                             uint32_t modulus);

#if defined(__AVX2__)
// Reconstruct one block of rows from packed RNS residues using AVX2.
void ReconstructRnsBlockAvx2(uint32_t* dst_blk,
                             const uint8_t* src_blk,
                             uint32_t local_rows,
                             uint32_t stride,
                             const RnsBasis& basis,
                             uint32_t modulus);
#endif

}  // namespace emvp

#endif  // EMVP_RNS_H_
