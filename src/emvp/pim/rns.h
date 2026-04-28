#ifndef EMVP_RNS_H_
#define EMVP_RNS_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace emvp {

// RNS modulus info metadata (matches DPU-side struct)
struct RnsModulusInfo {
  uint8_t modulus;       // Small RNS modulus (< 256)
  uint8_t reserved0;     // Reserved for future use / padding
  uint16_t barrett_mu;   // floor(2^16 / modulus) for 16-bit Barrett reduction
};

// Selects pairwise-coprime vs prime moduli
enum class RnsModuliMode {
  kPairwiseCoprime = 0,
  kPrime = 1,
};

// RNS basis: holds all metadata needed for CRT reconstruction and conversions.
// Encapsulates moduli selection, dynamic range calculation, and auxiliary tables.
class RnsBasis {
 public:
  // Factory: default mode (respects EMVP_PIM_RNS_MODULI_MODE env var)
  static RnsBasis CreateDefault(uint32_t field_modulus, uint32_t dot_length);

  // Factory: explicit mode selection
  static RnsBasis CreateWithMode(uint32_t field_modulus, uint32_t dot_length,
                                  RnsModuliMode mode);

  // Public accessors for metadata (for compatibility with existing code)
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

  // Public member fields for direct access (maintains compatibility)
  std::vector<RnsModulusInfo> metadata;
  std::vector<unsigned __int128> prefix_products;
  std::vector<uint32_t> prefix_inverses;
  std::vector<uint32_t> prefix_mod_p;
  std::vector<uint32_t> garner_pair_inverses;
  unsigned __int128 dynamic_range = 1u;
};

// Builder: constructs RnsBasis with specified moduli mode.
// Encapsulates candidate selection, prefix computation, and Garner table build.
class RnsBasisBuilder {
 public:
  explicit RnsBasisBuilder(RnsModuliMode mode = RnsModuliMode::kPairwiseCoprime);

  // Build and return a new RnsBasis for the given field modulus and dot length.
  RnsBasis Build(uint32_t field_modulus, uint32_t dot_length);

 private:
  RnsModuliMode mode_;

  // Get candidate list based on mode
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
