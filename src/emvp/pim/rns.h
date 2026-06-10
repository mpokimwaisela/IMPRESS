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

  const std::vector<RnsModulusInfo>& Moduli() const { return metadata; }
  const std::vector<unsigned __int128>& PrefixProducts() const {
    return prefix_products;
  }
  const std::vector<uint32_t>& PrefixInverses() const {
    return prefix_inverses;
  }
  const std::vector<uint32_t>& PrefixModP() const { return prefix_mod_p; }
  const std::vector<uint32_t>& GarnerPairInverses() const {
    return garner_pair_inverses;
  }

  unsigned __int128 DynamicRange() const { return dynamic_range; }
  size_t NumModuli() const { return metadata.size(); }

  std::vector<RnsModulusInfo> metadata;
  std::vector<unsigned __int128> prefix_products;
  std::vector<uint32_t> prefix_inverses;
  std::vector<uint32_t> prefix_mod_p;
  std::vector<uint32_t> garner_pair_inverses;
  unsigned __int128 dynamic_range = 1u;
};


class RnsBasisBuilder {
 public:
  explicit RnsBasisBuilder(RnsModuliMode mode = RnsModuliMode::kPairwiseCoprime);

  RnsBasis Build(uint32_t field_modulus, uint32_t dot_length);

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
