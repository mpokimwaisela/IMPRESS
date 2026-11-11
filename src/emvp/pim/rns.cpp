#include "rns.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace emvp {

namespace {

static constexpr uint32_t kFermatP = 65537u;

RnsModuliMode GetRnsModuliMode() {
  const char* raw = std::getenv("EMVP_PIM_RNS_MODULI_MODE");
  if (raw == nullptr || raw[0] == '\0' || 
      std::string(raw) == "coprime" || 
      std::string(raw) == "pairwise_coprime" ||
      std::string(raw) == "pairwise-coprime") {
    return RnsModuliMode::kPairwiseCoprime;
  }
  if (std::string(raw) == "prime" || std::string(raw) == "primes") {
    return RnsModuliMode::kPrime;
  }
  throw std::runtime_error(
      std::string("Invalid value for EMVP_PIM_RNS_MODULI_MODE: ") + raw +
      " (expected 'coprime' or 'prime').");
}

}  // namespace

static inline uint32_t ReduceU16ModSmall(uint32_t value,
                                         const RnsModulusInfo& info) {
  const uint32_t modulus = info.modulus;
  const uint32_t q = (value * static_cast<uint32_t>(info.barrett_mu)) >> 16;
  uint32_t r = value - q * modulus;
  if (r >= modulus) {
    r -= modulus;
  }
  if (r >= modulus) {
    r -= modulus;
  }
  return r;
}

uint32_t ReconstructRnsValue(const uint8_t* residues,
                             uint32_t stride,
                             const RnsBasis& basis,
                             uint32_t modulus) {
  const size_t nr_moduli = basis.metadata.size();
  uint32_t coeff_local[16];
  std::vector<uint32_t> coeff_dynamic;
  uint32_t* coeff = coeff_local;
  if (nr_moduli > 16u) {
    coeff_dynamic.resize(nr_moduli, 0u);
    coeff = coeff_dynamic.data();
  }

  coeff[0] = residues[0];
  uint64_t result = coeff[0] % modulus;
  for (size_t i = 1; i < nr_moduli; ++i) {
    const RnsModulusInfo& info = basis.metadata[i];
    const uint32_t mi = info.modulus;
    uint32_t t = residues[i * stride];
    for (size_t j = 0; j < i; ++j) {
      const uint32_t coeff_mod = ReduceU16ModSmall(coeff[j], info);
      t += mi - coeff_mod;
      if (t >= mi) {
        t -= mi;
      }
      t = ReduceU16ModSmall(
          t * basis.garner_pair_inverses[i * nr_moduli + j], info);
    }
    coeff[i] = t;
    result += static_cast<uint64_t>(t) * basis.prefix_mod_p[i];
    result %= modulus;
  }
  return static_cast<uint32_t>(result);
}

#if defined(__AVX2__)
static inline __m256i Load8ResiduesAsU32(const uint8_t* ptr) {
  const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
  return _mm256_cvtepu8_epi32(bytes);
}

static inline __m256i ReduceSmallModAvx2(__m256i value,
                                         __m256i mod_vec,
                                         __m256i mu_vec) {
  const __m256i q =
      _mm256_srli_epi32(_mm256_mullo_epi32(value, mu_vec), 16);
  __m256i r = _mm256_sub_epi32(value, _mm256_mullo_epi32(q, mod_vec));
  const __m256i mod_minus_1 =
      _mm256_sub_epi32(mod_vec, _mm256_set1_epi32(1));
  const __m256i ge_mask = _mm256_cmpgt_epi32(r, mod_minus_1);
  r = _mm256_sub_epi32(r, _mm256_and_si256(ge_mask, mod_vec));
  const __m256i ge_mask2 = _mm256_cmpgt_epi32(r, mod_minus_1);
  return _mm256_sub_epi32(r, _mm256_and_si256(ge_mask2, mod_vec));
}

static inline __m256i ReduceModFermatAvx2(__m256i value) {
  const __m256i low_mask = _mm256_set1_epi32(0xFFFF);
  const __m256i mod_vec = _mm256_set1_epi32(static_cast<int>(kFermatP));
  const __m256i zero = _mm256_setzero_si256();
  const __m256i lo = _mm256_and_si256(value, low_mask);
  const __m256i hi = _mm256_srli_epi32(value, 16);
  const __m256i reduced = _mm256_sub_epi32(lo, hi);
  const __m256i neg_mask = _mm256_cmpgt_epi32(zero, reduced);
  return _mm256_add_epi32(reduced, _mm256_and_si256(neg_mask, mod_vec));
}

void ReconstructRnsBlockAvx2(uint32_t* dst_blk,
                             const uint8_t* src_blk,
                             uint32_t local_rows,
                             uint32_t stride,
                             const RnsBasis& basis,
                             uint32_t modulus) {
  constexpr size_t kMaxAvxResidues = 16u;
  const size_t nr_moduli = basis.metadata.size();
  if (nr_moduli == 0u || nr_moduli > kMaxAvxResidues) {
    for (uint32_t row = 0; row < local_rows; ++row) {
      dst_blk[row] = ReconstructRnsValue(src_blk + row, stride, basis, modulus);
    }
    return;
  }

  const uint8_t* plane_bases[kMaxAvxResidues];
  for (size_t i = 0; i < nr_moduli; ++i) {
    plane_bases[i] = src_blk + i * static_cast<size_t>(stride);
  }

  uint32_t row = 0;
  const bool use_fermat_fastpath = (modulus == kFermatP);
  for (; row + 8u <= local_rows; row += 8u) {
    __m256i coeff[kMaxAvxResidues];

    coeff[0] = Load8ResiduesAsU32(plane_bases[0] + row);
    for (size_t i = 1; i < nr_moduli; ++i) {
      const RnsModulusInfo& info = basis.metadata[i];
      const uint32_t mi = info.modulus;
      const __m256i mi_vec = _mm256_set1_epi32(static_cast<int>(mi));
      const __m256i mu_vec =
          _mm256_set1_epi32(static_cast<int>(info.barrett_mu));
      const __m256i mi_minus_1_vec =
          _mm256_set1_epi32(static_cast<int>(mi - 1u));
      __m256i t = Load8ResiduesAsU32(plane_bases[i] + row);

      for (size_t j = 0; j < i; ++j) {
        const __m256i coeff_mod = ReduceSmallModAvx2(coeff[j], mi_vec, mu_vec);
        const __m256i diff =
            _mm256_add_epi32(t, _mm256_sub_epi32(mi_vec, coeff_mod));
        const __m256i diff_sub = _mm256_sub_epi32(diff, mi_vec);
        const __m256i ge_mask =
            _mm256_cmpgt_epi32(diff, mi_minus_1_vec);
        t = _mm256_blendv_epi8(diff, diff_sub, ge_mask);

        const __m256i inv_vec = _mm256_set1_epi32(
            static_cast<int>(basis.garner_pair_inverses[i * nr_moduli + j]));
        const __m256i prod = _mm256_mullo_epi32(t, inv_vec);
        t = ReduceSmallModAvx2(prod, mi_vec, mu_vec);
      }

      coeff[i] = t;
    }

    if (use_fermat_fastpath) {
      __m256i result = coeff[0];
      for (size_t i = 1; i < nr_moduli; ++i) {
        const __m256i prefix_vec =
            _mm256_set1_epi32(static_cast<int>(basis.prefix_mod_p[i]));
        result = _mm256_add_epi32(
            result, _mm256_mullo_epi32(coeff[i], prefix_vec));
      }
      result = ReduceModFermatAvx2(result);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_blk + row), result);
    } else {
      alignas(32) uint32_t coeff_lanes[kMaxAvxResidues][8];
      for (size_t i = 0; i < nr_moduli; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i*>(coeff_lanes[i]),
                           coeff[i]);
      }

      for (uint32_t lane = 0; lane < 8u; ++lane) {
        uint64_t result = coeff_lanes[0][lane] % modulus;
        for (size_t i = 1; i < nr_moduli; ++i) {
          result += static_cast<uint64_t>(coeff_lanes[i][lane]) *
                    basis.prefix_mod_p[i];
          result %= modulus;
        }
        dst_blk[row + lane] = static_cast<uint32_t>(result);
      }
    }
  }

  for (; row < local_rows; ++row) {
    dst_blk[row] = ReconstructRnsValue(src_blk + row, stride, basis, modulus);
  }
}
#endif


RnsBasisBuilder::RnsBasisBuilder(RnsModuliMode mode) : mode_(mode) {}

std::vector<uint8_t> RnsBasisBuilder::GetCandidates() const {
  if (mode_ == RnsModuliMode::kPrime) {
    // Hardcoded list of prime candidates in descending order
    static const std::vector<uint8_t> kRnsPrimeCandidates = {
        251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179,
        173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103,
        101,  97,  89,  83,  79,  73,  71,  67,  61,  59,  53,  47,  43,  41,
         37,  31,  29,  23,  19,  17,  13,  11,   7,   5,   3,   2,
    };
    return kRnsPrimeCandidates;
  } else {
    // Pairwise coprime: greedily select from 255 down to 2
    // Each number must have gcd=1 with all previously selected
    std::vector<uint8_t> candidates;
    candidates.reserve(64);
    for (int candidate = 255; candidate >= 2; --candidate) {
      bool ok = true;
      for (uint8_t chosen : candidates) {
        if (std::gcd(candidate, static_cast<int>(chosen)) != 1) {
          ok = false;
          break;
        }
      }
      if (ok) {
        candidates.push_back(static_cast<uint8_t>(candidate));
      }
    }
    return candidates;
  }
}

uint32_t RnsBasisBuilder::ModInverse(uint32_t a, uint32_t mod) const {
  // Extended Euclidean algorithm to compute modular inverse
  int32_t t = 0;
  int32_t new_t = 1;
  int32_t r = static_cast<int32_t>(mod);
  int32_t new_r = static_cast<int32_t>(a % mod);

  while (new_r != 0) {
    const int32_t q = r / new_r;

    const int32_t next_t = t - q * new_t;
    t = new_t;
    new_t = next_t;

    const int32_t next_r = r - q * new_r;
    r = new_r;
    new_r = next_r;
  }

  if (r != 1) {
    throw std::runtime_error("RnsBasisBuilder: modular inverse does not exist.");
  }
  if (t < 0) {
    t += static_cast<int32_t>(mod);
  }
  return static_cast<uint32_t>(t);
}

RnsBasis RnsBasisBuilder::Build(uint32_t field_modulus, uint32_t dot_length,
                                bool centered) {
  if (field_modulus <= 1u) {
    throw std::runtime_error("RnsBasisBuilder: field_modulus > 1 required.");
  }

  RnsBasis basis;
  basis.dynamic_range = 1u;
  uint32_t prefix_mod_p = 1u % field_modulus;

  // Compute dynamic range target
  const unsigned __int128 max_term =
      static_cast<unsigned __int128>(field_modulus - 1u) *
      static_cast<unsigned __int128>(field_modulus - 1u);
  const unsigned __int128 half = (field_modulus - 1u) / 2u;
  const unsigned __int128 centered_bound =
      static_cast<unsigned __int128>(dot_length) * half * half;  // B
  const unsigned __int128 target =
      centered ? 2u * centered_bound + 1u
               : static_cast<unsigned __int128>(dot_length) * max_term + 1u;

  // Greedily add moduli until dynamic range exceeds target
  const auto add_candidate = [&](uint8_t candidate) {
    RnsModulusInfo info{};
    info.modulus = candidate;
    info.reserved0 = 0u;
    info.barrett_mu = static_cast<uint16_t>(65536u / candidate);

    basis.metadata.push_back(info);
    basis.prefix_mod_p.push_back(prefix_mod_p);

    basis.dynamic_range *= static_cast<unsigned __int128>(candidate);
    prefix_mod_p = static_cast<uint32_t>(
        (static_cast<uint64_t>(prefix_mod_p) * candidate) % field_modulus);
  };

  for (uint8_t candidate : GetCandidates()) {
    add_candidate(candidate);
    if (basis.dynamic_range > target) {
      break;
    }
  }

  if (basis.dynamic_range <= target) {
    throw std::runtime_error(
        "RnsBasisBuilder: unable to build RNS basis with sufficient dynamic range.");
  }

  if (centered) {
    basis.centered = true;
    for (const auto& info : basis.metadata) {
      basis.centered_offsets.push_back(
          static_cast<uint8_t>(centered_bound % info.modulus));
    }
    basis.centered_offset_mod_p =
        static_cast<uint32_t>(centered_bound % field_modulus);
  }

  // Build Garner pair inverses: inv[i][j] = inv of m[j] mod m[i]
  const size_t nr_moduli = basis.metadata.size();
  basis.garner_pair_inverses.assign(nr_moduli * nr_moduli, 0u);
  for (size_t i = 1; i < nr_moduli; ++i) {
    const uint32_t mi = basis.metadata[i].modulus;
    for (size_t j = 0; j < i; ++j) {
      const uint32_t mj = basis.metadata[j].modulus;
      basis.garner_pair_inverses[i * nr_moduli + j] =
          ModInverse(mj % mi, mi);
    }
  }

  return basis;
}

// RnsBasis factory methods

RnsBasis RnsBasis::CreateDefault(uint32_t field_modulus, uint32_t dot_length) {
  const RnsModuliMode mode = GetRnsModuliMode();
  return CreateWithMode(field_modulus, dot_length, mode);
}

RnsBasis RnsBasis::CreateCentered(uint32_t field_modulus,
                                  uint32_t dot_length) {
  RnsBasisBuilder builder(GetRnsModuliMode());
  return builder.Build(field_modulus, dot_length, /*centered=*/true);
}

RnsBasis RnsBasis::CreateWithMode(uint32_t field_modulus, uint32_t dot_length,
                                   RnsModuliMode mode) {
  RnsBasisBuilder builder(mode);
  return builder.Build(field_modulus, dot_length);
}

}  // namespace emvp
