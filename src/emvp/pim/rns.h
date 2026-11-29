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

  static RnsBasis CreateCentered(uint32_t field_modulus, uint32_t dot_length);

  const std::vector<RnsModulusInfo> &Moduli() const { return metadata; }
  const std::vector<uint32_t> &PrefixModP() const { return prefix_mod_p; }
  const std::vector<uint32_t> &GarnerPairInverses() const {
    return garner_pair_inverses;
  }

  unsigned __int128 DynamicRange() const { return dynamic_range; }
  size_t NumModuli() const { return metadata.size(); }

  std::vector<RnsModulusInfo> metadata;
  std::vector<uint32_t> prefix_mod_p;
  std::vector<uint32_t> garner_pair_inverses;
  unsigned __int128 dynamic_range = 1u;

  bool centered = false;
  std::vector<uint8_t> centered_offsets;
  uint32_t centered_offset_mod_p = 0u;
};

inline uint8_t CenteredResidue(uint32_t v, uint32_t p, uint32_t m) {
  if (v <= (p - 1u) / 2u)
    return static_cast<uint8_t>(v % m);
  const uint32_t neg = (p - v) % m;
  return static_cast<uint8_t>(neg == 0u ? 0u : m - neg);
}

class RnsBasisBuilder {
public:
  explicit RnsBasisBuilder(
      RnsModuliMode mode = RnsModuliMode::kPairwiseCoprime);

  RnsBasis Build(uint32_t field_modulus, uint32_t dot_length,
                 bool centered = false);

private:
  RnsModuliMode mode_;

  std::vector<uint8_t> GetCandidates() const;

  uint32_t ModInverse(uint32_t a, uint32_t mod) const;
};

uint32_t ReconstructRnsValue(const uint8_t *residues, uint32_t stride,
                             const RnsBasis &basis, uint32_t modulus);

#if defined(__AVX2__)
void ReconstructRnsBlockAvx2(uint32_t *dst_blk, const uint8_t *src_blk,
                             uint32_t local_rows, uint32_t stride,
                             const RnsBasis &basis, uint32_t modulus);
#endif

}

#endif
