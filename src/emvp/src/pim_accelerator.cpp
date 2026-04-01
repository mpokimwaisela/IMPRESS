#include "emvp/pim_accelerator.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.h"
#include "emvp/profiler.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef ENABLE_PIM

extern "C" {
#include <dpu.h>
}

namespace emvp {

static uint32_t ceil_div(uint32_t num, uint32_t den) {
  return (num + den - 1u) / den;
}

static uint32_t round_up_multiple(uint32_t v, uint32_t mul) {
  return ((v + mul - 1u) / mul) * mul;
}

static constexpr uint32_t kFermatP = 65537u;
static constexpr uint32_t kDlogZeroLog = 0xFFFFFFFFu;
static constexpr uint32_t kRnsPack8Rows = 8u;
static constexpr uint32_t kRnsPack8ColsPerChunk = 32u;
static constexpr uint32_t kRnsPack8TaskletBudgetBytes = 2048u;
static constexpr uint32_t kRnsPack8KernelBlockBytes = 256u;
static constexpr uint32_t kRnsPack8SeqreadCacheBytes = 1024u;
static constexpr uint32_t kRnsSeqreadAlignElems = 8u;

enum class KernelMode {
  kStandard = 0,
  kDlog = 1,
  kRns = 2,
  kRnsPack8 = 3,
  kRnsPack8Seqread = 4,
};

static bool IsDlogKernelBinary(const char *binary_path) {
  return binary_path != nullptr &&
         std::string(binary_path).find("dpu_gemv_dlog") != std::string::npos;
}

static bool IsRnsKernelBinary(const char *binary_path) {
  return binary_path != nullptr &&
         std::string(binary_path).find("dpu_gemv_rns") != std::string::npos;
}

static bool IsRnsPack8KernelBinary(const char *binary_path) {
  if (binary_path == nullptr) {
    return false;
  }
  const std::string path(binary_path);
  return path.find("dpu_gemv_rns_pack8") != std::string::npos &&
         path.find("dpu_gemv_rns_pack8_seqread") == std::string::npos;
}

static bool IsRnsPack8SeqreadKernelBinary(const char *binary_path) {
  return binary_path != nullptr &&
         std::string(binary_path).find("dpu_gemv_rns_pack8_seqread") !=
             std::string::npos;
}

static bool IsRnsKernelMode(KernelMode mode) {
  return mode == KernelMode::kRns || mode == KernelMode::kRnsPack8 ||
         mode == KernelMode::kRnsPack8Seqread;
}

static bool UsesPack8RnsLayout(KernelMode mode) {
  return mode == KernelMode::kRnsPack8 ||
         mode == KernelMode::kRnsPack8Seqread;
}

static uint32_t ColumnAlignElemsForMode(KernelMode mode) {
  if (mode == KernelMode::kRnsPack8) {
    return kRnsPack8ColsPerChunk;
  }
  if (mode == KernelMode::kRnsPack8Seqread) {
    return kRnsSeqreadAlignElems;
  }
  if (IsRnsKernelMode(mode)) {
    return 8u;
  }
  return 8u / sizeof(uint32_t);
}

static uint32_t RowAlignElemsForMode(KernelMode mode) {
  if (UsesPack8RnsLayout(mode)) {
    return kRnsPack8Rows;
  }
  if (IsRnsKernelMode(mode)) {
    return 8u;
  }
  return 8u / sizeof(uint32_t);
}

static KernelMode DetectKernelMode(const char *binary_path) {
  if (IsDlogKernelBinary(binary_path)) {
    return KernelMode::kDlog;
  }
  if (IsRnsPack8SeqreadKernelBinary(binary_path)) {
    return KernelMode::kRnsPack8Seqread;
  }
  if (IsRnsPack8KernelBinary(binary_path)) {
    return KernelMode::kRnsPack8;
  }
  if (IsRnsKernelBinary(binary_path)) {
    return KernelMode::kRns;
  }
  return KernelMode::kStandard;
}

static std::vector<uint32_t> BuildHostDlogTable() {
  std::vector<uint32_t> table(kFermatP, kDlogZeroLog);
  uint64_t power = 1;
  for (uint32_t n = 0; n < 65536u; ++n) {
    table[static_cast<uint32_t>(power)] = n;
    power = (power * 3u) % kFermatP;
  }
  return table;
}

struct RnsBasis {
  std::vector<rns_modulus_info_t> metadata;
  std::vector<unsigned __int128> prefix_products;
  std::vector<uint32_t> prefix_inverses;
  std::vector<uint32_t> prefix_mod_p;
  std::vector<uint32_t> garner_pair_inverses;
  unsigned __int128 dynamic_range = 1;
};

static uint32_t ModInverseU32(uint32_t a, uint32_t mod) {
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
    throw std::runtime_error("PimContext: failed to build RNS inverse.");
  }
  if (t < 0) {
    t += static_cast<int32_t>(mod);
  }
  return static_cast<uint32_t>(t);
}

static RnsBasis BuildRnsBasis(uint32_t modulus, uint32_t dot_length) {
  if (modulus <= 1u) {
    throw std::runtime_error("PimContext: RNS kernel requires modulus > 1.");
  }

  static constexpr uint8_t kRnsModulusCandidates[] = {
      251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191, 181, 179,
      173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113, 109, 107, 103,
      101,  97,  89,  83,  79,  73,  71,  67,  61,  59,  53,  47,  43,  41,
       37,  31,  29,  23,  19,  17,  13,  11,   7,   5,   3,   2,
  };

  const unsigned __int128 max_term =
      static_cast<unsigned __int128>(modulus - 1u) *
      static_cast<unsigned __int128>(modulus - 1u);
  const unsigned __int128 target =
      static_cast<unsigned __int128>(dot_length) * max_term + 1u;

  RnsBasis basis;
  basis.dynamic_range = 1u;
  uint32_t prefix_mod_p = 1u % modulus;

  for (uint8_t candidate : kRnsModulusCandidates) {
    rns_modulus_info_t info{};
    info.modulus = candidate;
    info.reserved0 = 0u;
    info.barrett_mu = static_cast<uint16_t>(65536u / candidate);

    basis.metadata.push_back(info);
    basis.prefix_products.push_back(basis.dynamic_range);
    basis.prefix_mod_p.push_back(prefix_mod_p);
    if (basis.metadata.size() == 1u) {
      basis.prefix_inverses.push_back(0u);
    } else {
      const uint32_t prefix_mod =
          static_cast<uint32_t>(basis.dynamic_range % candidate);
      basis.prefix_inverses.push_back(ModInverseU32(prefix_mod, candidate));
    }

    basis.dynamic_range *= static_cast<unsigned __int128>(candidate);
    prefix_mod_p = static_cast<uint32_t>(
        (static_cast<uint64_t>(prefix_mod_p) * candidate) % modulus);
    if (basis.dynamic_range > target) {
      break;
    }
  }

  if (basis.dynamic_range <= target) {
    throw std::runtime_error(
        "PimContext: unable to build an 8-bit RNS basis with enough dynamic range.");
  }

  const size_t nr_moduli = basis.metadata.size();
  basis.garner_pair_inverses.assign(nr_moduli * nr_moduli, 0u);
  for (size_t i = 1; i < nr_moduli; ++i) {
    const uint32_t mi = basis.metadata[i].modulus;
    for (size_t j = 0; j < i; ++j) {
      const uint32_t mj = basis.metadata[j].modulus;
      basis.garner_pair_inverses[i * nr_moduli + j] =
          ModInverseU32(mj % mi, mi);
    }
  }

  return basis;
}

static inline uint32_t ReduceU16ModSmall(uint32_t value,
                                         const rns_modulus_info_t &info) {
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

static uint32_t ReconstructRnsValue(const uint8_t *residues, uint32_t stride,
                                    const RnsBasis &basis, uint32_t modulus) {
  const size_t nr_moduli = basis.metadata.size();
  uint32_t coeff_local[16];
  std::vector<uint32_t> coeff_dynamic;
  uint32_t *coeff = coeff_local;
  if (nr_moduli > 16u) {
    coeff_dynamic.resize(nr_moduli, 0u);
    coeff = coeff_dynamic.data();
  }

  coeff[0] = residues[0];
  uint64_t result = coeff[0] % modulus;
  for (size_t i = 1; i < nr_moduli; ++i) {
    const rns_modulus_info_t &info = basis.metadata[i];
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
static inline __m256i Load8ResiduesAsU32(const uint8_t *ptr) {
  const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(ptr));
  return _mm256_cvtepu8_epi32(bytes);
}

static inline __m256i ReduceSmallModAvx2(__m256i value, __m256i mod_vec,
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

static void ReconstructRnsBlockAvx2(uint32_t *dst_blk, const uint8_t *src_blk,
                                    uint32_t local_rows, uint32_t stride,
                                    const RnsBasis &basis, uint32_t modulus) {
  constexpr size_t kMaxAvxResidues = 16u;
  const size_t nr_moduli = basis.metadata.size();
  if (nr_moduli == 0u || nr_moduli > kMaxAvxResidues) {
    for (uint32_t row = 0; row < local_rows; ++row) {
      dst_blk[row] = ReconstructRnsValue(src_blk + row, stride, basis, modulus);
    }
    return;
  }

  const uint8_t *plane_bases[kMaxAvxResidues];
  for (size_t i = 0; i < nr_moduli; ++i) {
    plane_bases[i] = src_blk + i * static_cast<size_t>(stride);
  }

  uint32_t row = 0;
  const bool use_fermat_fastpath = (modulus == kFermatP);
  for (; row + 8u <= local_rows; row += 8u) {
    __m256i coeff[kMaxAvxResidues];

    coeff[0] = Load8ResiduesAsU32(plane_bases[0] + row);
    for (size_t i = 1; i < nr_moduli; ++i) {
      const rns_modulus_info_t &info = basis.metadata[i];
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
      _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_blk + row), result);
    } else {
      alignas(32) uint32_t coeff_lanes[kMaxAvxResidues][8];
      for (size_t i = 0; i < nr_moduli; ++i) {
        _mm256_store_si256(reinterpret_cast<__m256i *>(coeff_lanes[i]),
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

enum PimProfileStage : size_t {
  kPackQueryStage = 0,
  kH2DQueryStage = 1,
  kKernelStage = 2,
  kD2HResultStage = 3,
  kResultReconstructStage = 4,
  kUnpackStage = 5,
  kPimProfileStageCount = 6,
};

static inline void CopyU32Vectorized(uint32_t *dst, const uint32_t *src,
                                     size_t count) {
#if defined(__AVX2__)
  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256i v =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), v);
  }
  for (; i < count; ++i) {
    dst[i] = src[i];
  }
#else
  if (count > 0) {
    std::memcpy(dst, src, count * sizeof(uint32_t));
  }
#endif
}

struct PimContext::Impl {
  struct dpu_set_t dpu_set;
  uint32_t nr_dpus = 0;
  bool allocated = false;
  bool matrix_loaded = false;
  KernelMode kernel_mode = KernelMode::kStandard;

  // Layout params cached from LoadMatrix
  uint32_t m_rows = 0;
  uint32_t n_cols = 0;
  uint32_t s_blocks = 0;
  uint32_t b_cols = 0;
  uint32_t p_mod = 0;

  uint32_t rows_per_dpu = 0;
  uint32_t max_rows = 0;
  uint32_t n_size_pad = 0;

  size_t elems_A_per_dpu = 0;
  size_t elems_B_per_dpu = 0;
  size_t elems_C_per_dpu = 0;
  size_t bytes_A_per_dpu = 0;
  size_t bytes_B_per_dpu = 0;
  size_t bytes_C_per_dpu = 0;
  size_t bytes_meta_per_dpu = 0;
  std::vector<uint32_t> host_dlog_table;
  RnsBasis rns_basis;

  // Reused per-query host scratch buffers (avoid repeated allocations).
  mutable std::vector<uint32_t> packed_B;
  mutable std::vector<uint32_t> packed_C;
  mutable std::vector<uint32_t> unpack_buffer;
  mutable std::vector<uint8_t> packed_B_rns;
  mutable std::vector<uint8_t> packed_C_rns;
  mutable Profiler profiler{kPimProfileStageCount};
  PimAnswerTiming last_answer_timing;

  ~Impl() {
    if (allocated) {
      dpu_free(dpu_set);
    }
  }
};

PimContext::PimContext(uint32_t nr_dpus, const char *dpu_binary)
    : impl_(std::make_unique<Impl>()) {
  const char *binary = dpu_binary ? dpu_binary : "./dpu_gemv_fermat.bin";
  impl_->kernel_mode = DetectKernelMode(binary);

  DPU_ASSERT(dpu_alloc(nr_dpus == 0 ? DPU_ALLOCATE_ALL : nr_dpus, nullptr,
                       &impl_->dpu_set));
  impl_->allocated = true;

  DPU_ASSERT(dpu_load(impl_->dpu_set, binary, nullptr));
  DPU_ASSERT(dpu_get_nr_dpus(impl_->dpu_set, &impl_->nr_dpus));
}

PimContext::~PimContext() = default;
PimContext::PimContext(PimContext &&) noexcept = default;
PimContext &PimContext::operator=(PimContext &&) noexcept = default;

void PimContext::LoadMatrix(const Matrix &encoded_matrix, uint32_t s,
                            uint32_t p) {
  const uint32_t m = encoded_matrix.rows;
  const uint32_t n = encoded_matrix.cols;
  const uint32_t b = n / s;

  const uint32_t col_align_elems =
      ColumnAlignElemsForMode(impl_->kernel_mode);
  const uint32_t row_align_elems = RowAlignElemsForMode(impl_->kernel_mode);
  const uint32_t n_size_pad = round_up_multiple(b, col_align_elems);

  const uint32_t rows_per_dpu = ceil_div(m, impl_->nr_dpus);
  const uint32_t max_rows =
      std::max(row_align_elems,
               round_up_multiple(rows_per_dpu, row_align_elems));

  const size_t elems_A = static_cast<size_t>(s) * max_rows * n_size_pad;
  const size_t elems_B = static_cast<size_t>(s) * n_size_pad;
  const size_t elems_C = static_cast<size_t>(s) * max_rows;

  // Store layout for Answer()
  impl_->m_rows = m;
  impl_->n_cols = n;
  impl_->s_blocks = s;
  impl_->b_cols = b;
  impl_->p_mod = p;
  impl_->rows_per_dpu = rows_per_dpu;
  impl_->max_rows = max_rows;
  impl_->n_size_pad = n_size_pad;
  impl_->elems_A_per_dpu = elems_A;
  impl_->elems_B_per_dpu = elems_B;
  impl_->elems_C_per_dpu = elems_C;
  impl_->bytes_meta_per_dpu = 0u;

  if (impl_->kernel_mode == KernelMode::kDlog) {
    if (p != kFermatP) {
      throw std::runtime_error(
          "PimContext: dlog kernel requires modulus p = 65537.");
    }
    if (impl_->host_dlog_table.empty()) {
      impl_->host_dlog_table = BuildHostDlogTable();
    }
    impl_->bytes_A_per_dpu = elems_A * sizeof(uint32_t);
    impl_->bytes_B_per_dpu = elems_B * sizeof(uint32_t);
    impl_->bytes_C_per_dpu = elems_C * sizeof(uint32_t);
  } else if (IsRnsKernelMode(impl_->kernel_mode)) {
    impl_->rns_basis = BuildRnsBasis(p, b);
    impl_->bytes_A_per_dpu =
        elems_A * impl_->rns_basis.metadata.size() * sizeof(uint8_t);
    impl_->bytes_B_per_dpu =
        elems_B * impl_->rns_basis.metadata.size() * sizeof(uint8_t);
    impl_->bytes_C_per_dpu =
        elems_C * impl_->rns_basis.metadata.size() * sizeof(uint8_t);
    impl_->bytes_meta_per_dpu =
        round_up_multiple(
            static_cast<uint32_t>(impl_->rns_basis.metadata.size() *
                                  sizeof(rns_modulus_info_t)),
            8u);
    if (impl_->kernel_mode == KernelMode::kRnsPack8 ||
        impl_->kernel_mode == KernelMode::kRnsPack8Seqread) {
      const uint32_t kernel_cache_bytes =
          (impl_->kernel_mode == KernelMode::kRnsPack8)
              ? kRnsPack8KernelBlockBytes
              : kRnsPack8SeqreadCacheBytes;
      const uint32_t tasklet_bytes =
          kernel_cache_bytes + n_size_pad +
          static_cast<uint32_t>(impl_->bytes_meta_per_dpu) + 64u;
      if (tasklet_bytes > kRnsPack8TaskletBudgetBytes) {
        throw std::runtime_error(
            "PimContext: rns_pack8 tasklet WRAM use (" +
            std::to_string(tasklet_bytes) +
            " bytes) exceeds 2048-byte budget. Reduce b or use another kernel.");
      }
    }
  } else {
    impl_->bytes_A_per_dpu = elems_A * sizeof(uint32_t);
    impl_->bytes_B_per_dpu = elems_B * sizeof(uint32_t);
    impl_->bytes_C_per_dpu = elems_C * sizeof(uint32_t);
  }

  // Check MRAM capacity (62 MiB soft limit per DPU)
  size_t bytes_per_dpu =
      impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu + impl_->bytes_C_per_dpu;
  if (impl_->kernel_mode == KernelMode::kDlog && p == 65537u) {
    // Account for dlog tables placed after C.
    bytes_per_dpu = ((bytes_per_dpu + 7u) & ~static_cast<size_t>(7u)) +
                    65538u * sizeof(uint32_t)    // log_table
                    + 65536u * sizeof(uint32_t); // exp_table
  } else if (IsRnsKernelMode(impl_->kernel_mode)) {
    bytes_per_dpu =
        ((bytes_per_dpu + 7u) & ~static_cast<size_t>(7u)) +
        impl_->bytes_meta_per_dpu;
  }
  const size_t mram_limit = static_cast<size_t>(62) * 1024 * 1024;
  if (bytes_per_dpu > mram_limit) {
    throw std::runtime_error(
        "PimContext: per-DPU data (" + std::to_string(bytes_per_dpu) +
        " bytes) exceeds MRAM limit (" + std::to_string(mram_limit) +
        " bytes). Use more DPUs or smaller params.");
  }

  // Pack per-DPU arguments
  std::vector<dpu_arguments_t> input_args(impl_->nr_dpus);
  const uint32_t pad_value =
      (impl_->kernel_mode == KernelMode::kDlog) ? kDlogZeroLog : 0u;

  // Pack per-DPU arguments first. This is shared by all kernels.
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (uint32_t d = 0; d < impl_->nr_dpus; d++) {
    const uint32_t global_row_start = d * rows_per_dpu;
    const uint32_t local_rows =
        (global_row_start < m) ? std::min(rows_per_dpu, m - global_row_start)
                               : 0u;

    input_args[d].n_size = b;
    input_args[d].n_size_pad = n_size_pad;
    input_args[d].nr_rows = local_rows;
    input_args[d].max_rows = max_rows;
    input_args[d].nr_blocks = s;
    input_args[d].modulus = p;
    input_args[d].aux_data_0 = IsRnsKernelMode(impl_->kernel_mode)
                                   ? static_cast<uint32_t>(
                                         impl_->rns_basis.metadata.size())
                                   : 0u;
  }

  // Transfer arguments
  uint32_t i = 0;
  struct dpu_set_t dpu;
  DPU_FOREACH(impl_->dpu_set, dpu, i) {
    DPU_ASSERT(dpu_prepare_xfer(dpu, &input_args[i]));
  }
  DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU,
                           "DPU_INPUT_ARGUMENTS", 0, sizeof(dpu_arguments_t),
                           DPU_XFER_DEFAULT));

  if (IsRnsKernelMode(impl_->kernel_mode)) {
    std::vector<uint8_t> packed_A(
        static_cast<size_t>(impl_->nr_dpus) * impl_->bytes_A_per_dpu, 0u);
    const size_t nr_planes = impl_->rns_basis.metadata.size();
    const size_t total_dpu_plane_blocks =
        static_cast<size_t>(impl_->nr_dpus) * nr_planes *
        static_cast<size_t>(s);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t dpu_plane_block = 0; dpu_plane_block < total_dpu_plane_blocks;
         ++dpu_plane_block) {
      const size_t per_dpu_work = nr_planes * static_cast<size_t>(s);
      const uint32_t d =
          static_cast<uint32_t>(dpu_plane_block / per_dpu_work);
      const size_t plane_block =
          dpu_plane_block - static_cast<size_t>(d) * per_dpu_work;
      const size_t plane = plane_block / static_cast<size_t>(s);
      const uint32_t blk =
          static_cast<uint32_t>(plane_block - plane * static_cast<size_t>(s));
      const uint32_t global_row_start = d * rows_per_dpu;
      const uint32_t local_rows =
          (global_row_start < m) ? std::min(rows_per_dpu, m - global_row_start)
                                 : 0u;
      if (local_rows == 0u) {
        continue;
      }

      uint8_t *A_d =
          packed_A.data() + static_cast<size_t>(d) * impl_->bytes_A_per_dpu;
      const uint8_t mod = impl_->rns_basis.metadata[plane].modulus;
      uint8_t *dst_blk = A_d + (plane * static_cast<size_t>(s) + blk) *
                                   max_rows * n_size_pad;
      const uint32_t *src_blk = encoded_matrix.data.data() +
                                static_cast<size_t>(blk) * m * b +
                                static_cast<size_t>(global_row_start) * b;

      if (UsesPack8RnsLayout(impl_->kernel_mode)) {
        const uint32_t row_group_stride = n_size_pad * 8u;
        for (uint32_t lr = 0; lr < local_rows; ++lr) {
          const uint32_t *src = src_blk + static_cast<size_t>(lr) * b;
          const uint32_t row_group = lr >> 3;
          const uint32_t lane = lr & 7u;
          uint8_t *dst_group =
              dst_blk + static_cast<size_t>(row_group) * row_group_stride;
          for (uint32_t j = 0; j < b; ++j) {
            dst_group[static_cast<size_t>(j) * 8u + lane] =
                static_cast<uint8_t>(src[j] % mod);
          }
        }
      } else {
        for (uint32_t lr = 0; lr < local_rows; ++lr) {
          const uint32_t *src = src_blk + static_cast<size_t>(lr) * b;
          uint8_t *dst = dst_blk + static_cast<size_t>(lr) * n_size_pad;
          for (uint32_t j = 0; j < b; ++j) {
            dst[j] = static_cast<uint8_t>(src[j] % mod);
          }
        }
      }
    }

    i = 0;
    DPU_FOREACH(impl_->dpu_set, dpu, i) {
      DPU_ASSERT(dpu_prepare_xfer(
          dpu, packed_A.data() + static_cast<size_t>(i) * impl_->bytes_A_per_dpu));
    }
    DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU,
                             DPU_MRAM_HEAP_POINTER_NAME, 0,
                             impl_->bytes_A_per_dpu, DPU_XFER_DEFAULT));
  } else {
    std::vector<uint32_t> packed_A(
        static_cast<size_t>(impl_->nr_dpus) * elems_A, pad_value);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t d = 0; d < impl_->nr_dpus; d++) {
      const uint32_t global_row_start = d * rows_per_dpu;
      const uint32_t local_rows =
          (global_row_start < m) ? std::min(rows_per_dpu, m - global_row_start)
                                 : 0u;
      uint32_t *A_d = packed_A.data() + static_cast<size_t>(d) * elems_A;

      for (uint32_t blk = 0; blk < s; blk++) {
        for (uint32_t lr = 0; lr < local_rows; lr++) {
          const uint32_t gr = global_row_start + lr;
          const uint32_t *src = encoded_matrix.data.data() +
                                static_cast<size_t>(blk) * m * b +
                                static_cast<size_t>(gr) * b;
          uint32_t *dst = A_d + static_cast<size_t>(blk) * max_rows * n_size_pad +
                          static_cast<size_t>(lr) * n_size_pad;
          if (impl_->kernel_mode != KernelMode::kDlog) {
            CopyU32Vectorized(dst, src, b);
          } else {
            for (uint32_t j = 0; j < b; ++j) {
              const uint32_t v = src[j];
              dst[j] = (v == 0u) ? kDlogZeroLog : impl_->host_dlog_table[v];
            }
          }
        }
      }
    }

    i = 0;
    DPU_FOREACH(impl_->dpu_set, dpu, i) {
      DPU_ASSERT(dpu_prepare_xfer(dpu, packed_A.data() +
                                           static_cast<size_t>(i) * elems_A));
    }
    DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU,
                             DPU_MRAM_HEAP_POINTER_NAME, 0,
                             impl_->bytes_A_per_dpu, DPU_XFER_DEFAULT));
  }

  impl_->packed_C.assign(static_cast<size_t>(impl_->nr_dpus) * elems_C, 0);
  impl_->unpack_buffer.assign(static_cast<size_t>(s) * m, 0);
  if (IsRnsKernelMode(impl_->kernel_mode)) {
    impl_->packed_B.clear();
    impl_->packed_B_rns.assign(impl_->bytes_B_per_dpu, 0u);
    impl_->packed_C_rns.assign(
        static_cast<size_t>(impl_->nr_dpus) * impl_->bytes_C_per_dpu, 0u);
  } else {
    impl_->packed_B.assign(elems_B, pad_value);
    impl_->packed_B_rns.clear();
    impl_->packed_C_rns.clear();
  }

  constexpr uint32_t FERMAT_P = 65537u;
  constexpr uint32_t DLOG_LOG_TABLE_ENTRIES =
      65538u; // padded for 8-byte alignment
  constexpr uint32_t DLOG_EXP_TABLE_ENTRIES = 65536u;

  if (impl_->kernel_mode == KernelMode::kDlog && p == FERMAT_P) {
    size_t table_offset = impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu +
                          impl_->bytes_C_per_dpu;
    table_offset = (table_offset + 7u) & ~static_cast<size_t>(7u);

    std::vector<uint32_t> log_table(DLOG_LOG_TABLE_ENTRIES, 0xFFFFFFFFu);
    std::vector<uint32_t> exp_table(DLOG_EXP_TABLE_ENTRIES, 0);

    uint64_t power = 1;
    for (uint32_t n = 0; n < 65536u; n++) {
      exp_table[n] = static_cast<uint32_t>(power);
      log_table[static_cast<uint32_t>(power)] = n;
      power = (power * 3u) % FERMAT_P;
    }

    DPU_ASSERT(dpu_broadcast_to(
        impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
        static_cast<uint32_t>(table_offset), log_table.data(),
        DLOG_LOG_TABLE_ENTRIES * sizeof(uint32_t), DPU_XFER_DEFAULT));

    const uint32_t exp_offset = static_cast<uint32_t>(
        table_offset + DLOG_LOG_TABLE_ENTRIES * sizeof(uint32_t));
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                exp_offset, exp_table.data(),
                                DLOG_EXP_TABLE_ENTRIES * sizeof(uint32_t),
                                DPU_XFER_DEFAULT));
  } else if (IsRnsKernelMode(impl_->kernel_mode)) {
    size_t meta_offset = impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu +
                         impl_->bytes_C_per_dpu;
    meta_offset = (meta_offset + 7u) & ~static_cast<size_t>(7u);

    std::vector<uint8_t> meta_bytes(impl_->bytes_meta_per_dpu, 0u);
    std::memcpy(meta_bytes.data(), impl_->rns_basis.metadata.data(),
                impl_->rns_basis.metadata.size() * sizeof(rns_modulus_info_t));
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                static_cast<uint32_t>(meta_offset),
                                meta_bytes.data(),
                                impl_->bytes_meta_per_dpu, DPU_XFER_DEFAULT));
  }

  impl_->matrix_loaded = true;
}

void PimContext::RunAnswerImpl(const uint32_t *query_vec,
                               bool packed_result_layout) const {
  if (!impl_->matrix_loaded) {
    throw std::runtime_error("PimContext: matrix not loaded");
  }

  const uint32_t s = impl_->s_blocks;
  const uint32_t b = impl_->b_cols;
  const uint32_t m = impl_->m_rows;
  const uint32_t n_size_pad = impl_->n_size_pad;
  const size_t elems_B = impl_->elems_B_per_dpu;
  const size_t elems_C = impl_->elems_C_per_dpu;
  impl_->profiler.Reset();
  impl_->last_answer_timing = {};

  // Pack single-DPU query buffer B.
  {
    Profiler::ScopedTimer timer(impl_->profiler, kPackQueryStage);
    if (IsRnsKernelMode(impl_->kernel_mode)) {
      std::fill(impl_->packed_B_rns.begin(), impl_->packed_B_rns.end(), 0u);
      const size_t nr_planes = impl_->rns_basis.metadata.size();
      const size_t total_plane_blocks = nr_planes * static_cast<size_t>(s);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (size_t plane_block = 0; plane_block < total_plane_blocks;
           ++plane_block) {
        const size_t plane = plane_block / static_cast<size_t>(s);
        const uint32_t blk =
            static_cast<uint32_t>(plane_block - plane * static_cast<size_t>(s));
        const uint8_t mod = impl_->rns_basis.metadata[plane].modulus;
        uint8_t *dst = impl_->packed_B_rns.data() +
                       ((plane * static_cast<size_t>(s) + blk) * n_size_pad);
        const uint32_t *src = query_vec + static_cast<size_t>(blk) * b;
        for (uint32_t j = 0; j < b; ++j) {
          dst[j] = static_cast<uint8_t>(src[j] % mod);
        }
      }
    } else if (impl_->kernel_mode != KernelMode::kDlog) {
      uint32_t *packed_B = impl_->packed_B.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (uint32_t blk = 0; blk < s; ++blk) {
        CopyU32Vectorized(packed_B + static_cast<size_t>(blk) * n_size_pad,
                          query_vec + static_cast<size_t>(blk) * b, b);
      }
    } else {
      uint32_t *packed_B = impl_->packed_B.data();
      std::fill(packed_B, packed_B + elems_B, kDlogZeroLog);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (uint32_t blk = 0; blk < s; ++blk) {
        uint32_t *dst = packed_B + static_cast<size_t>(blk) * n_size_pad;
        const uint32_t *src = query_vec + static_cast<size_t>(blk) * b;
        for (uint32_t j = 0; j < b; ++j) {
          const uint32_t v = src[j];
          dst[j] = (v == 0u) ? kDlogZeroLog : impl_->host_dlog_table[v];
        }
      }
    }
  }

  // Broadcast B once to all DPUs (after matrix A).
  {
    Profiler::ScopedTimer timer(impl_->profiler, kH2DQueryStage);
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                static_cast<uint32_t>(impl_->bytes_A_per_dpu),
                                IsRnsKernelMode(impl_->kernel_mode)
                                    ? static_cast<const void *>(
                                          impl_->packed_B_rns.data())
                                    : static_cast<const void *>(
                                          impl_->packed_B.data()),
                                impl_->bytes_B_per_dpu,
                                DPU_XFER_DEFAULT));
  }

  // Launch DPU kernel
  {
    Profiler::ScopedTimer timer(impl_->profiler, kKernelStage);
    DPU_ASSERT(dpu_launch(impl_->dpu_set, DPU_SYNCHRONOUS));
  }

#ifdef DPU_PROFILE_LOG
  // Dump DPU logs (only useful with dpu_gemv_profile binary).
  // Build with: cmake -DENABLE_PIM=ON -DDPU_PROFILE_LOG=ON ..
  {
    uint32_t log_i = 0;
    struct dpu_set_t log_dpu;
    DPU_FOREACH(impl_->dpu_set, log_dpu, log_i) {
      if (log_i == 0) { // Print only DPU 0 to avoid flood; change to see all
        fprintf(stderr, "===== DPU %u profiling log =====\n", log_i);
        DPU_ASSERT(dpu_log_read(log_dpu, stderr));
      }
    }
  }
#endif

  // Read results from MRAM (after A + B) into reused buffer.
  uint32_t i = 0;
  struct dpu_set_t dpu;
  if (IsRnsKernelMode(impl_->kernel_mode)) {
    DPU_FOREACH(impl_->dpu_set, dpu, i) {
      DPU_ASSERT(dpu_prepare_xfer(
          dpu, impl_->packed_C_rns.data() +
                   static_cast<size_t>(i) * impl_->bytes_C_per_dpu));
    }
  } else {
    DPU_FOREACH(impl_->dpu_set, dpu, i) {
      DPU_ASSERT(dpu_prepare_xfer(dpu, impl_->packed_C.data() +
                                           static_cast<size_t>(i) * elems_C));
    }
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HResultStage);
    DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_FROM_DPU,
                             DPU_MRAM_HEAP_POINTER_NAME,
                             impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu,
                             impl_->bytes_C_per_dpu, DPU_XFER_DEFAULT));
  }

  if (IsRnsKernelMode(impl_->kernel_mode)) {
    {
      Profiler::ScopedTimer timer(impl_->profiler, kResultReconstructStage);
      if (packed_result_layout) {
        std::fill(impl_->packed_C.begin(), impl_->packed_C.end(), 0u);
      }
      const size_t total_dpu_blocks =
          static_cast<size_t>(impl_->nr_dpus) * impl_->s_blocks;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (size_t dpu_block = 0; dpu_block < total_dpu_blocks; ++dpu_block) {
        const uint32_t d =
            static_cast<uint32_t>(dpu_block / static_cast<size_t>(impl_->s_blocks));
        const uint32_t blk = static_cast<uint32_t>(
            dpu_block - static_cast<size_t>(d) * impl_->s_blocks);
        const uint32_t global_row_start = d * impl_->rows_per_dpu;
        if (global_row_start >= impl_->m_rows) {
          continue;
        }

        const uint32_t local_rows =
            std::min(impl_->rows_per_dpu, impl_->m_rows - global_row_start);
        const uint8_t *src_blk =
            impl_->packed_C_rns.data() +
            static_cast<size_t>(d) * impl_->bytes_C_per_dpu +
            static_cast<size_t>(blk) * impl_->max_rows;
        uint32_t *dst_blk = packed_result_layout
                                ? impl_->packed_C.data() +
                                      static_cast<size_t>(d) *
                                          impl_->elems_C_per_dpu +
                                      static_cast<size_t>(blk) *
                                          impl_->max_rows
                                : impl_->unpack_buffer.data() +
                                      static_cast<size_t>(blk) * m +
                                      global_row_start;

#if defined(__AVX2__)
        ReconstructRnsBlockAvx2(
            dst_blk, src_blk, local_rows,
            static_cast<uint32_t>(impl_->s_blocks * impl_->max_rows),
            impl_->rns_basis, impl_->p_mod);
#else
        for (uint32_t lr = 0; lr < local_rows; ++lr) {
          const uint8_t *residues = src_blk + lr;
          dst_blk[lr] = ReconstructRnsValue(
              residues,
              static_cast<uint32_t>(impl_->s_blocks * impl_->max_rows),
              impl_->rns_basis, impl_->p_mod);
        }
#endif
      }
    }
  }
}

std::vector<uint32_t>
PimContext::AnswerPacked(const uint32_t *query_vec) const {
  RunAnswerImpl(query_vec, true);
  impl_->last_answer_timing.pack_query_ns =
      impl_->profiler.Get(kPackQueryStage);
  impl_->last_answer_timing.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  impl_->last_answer_timing.kernel_ns = impl_->profiler.Get(kKernelStage);
  impl_->last_answer_timing.d2h_result_ns =
      impl_->profiler.Get(kD2HResultStage);
  impl_->last_answer_timing.result_reconstruct_ns =
      impl_->profiler.Get(kResultReconstructStage);
  impl_->last_answer_timing.unpack_result_ns =
      impl_->profiler.Get(kUnpackStage);
  return impl_->packed_C;
}

std::vector<uint32_t> PimContext::Answer(const uint32_t *query_vec) const {
  const uint32_t s = impl_->s_blocks;
  const uint32_t m = impl_->m_rows;
  const size_t elems_C = impl_->elems_C_per_dpu;
  RunAnswerImpl(query_vec, false);

  // Unpack results into [s][m] layout matching BlockMatVecProduct output
  uint32_t *result = impl_->unpack_buffer.data();

  // Copy contiguous slices per (block, dpu). This is much faster than
  // row-by-row scatter and lets libc memcpy use SIMD internally.
  if (!IsRnsKernelMode(impl_->kernel_mode)) {
    Profiler::ScopedTimer timer(impl_->profiler, kUnpackStage);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
      uint32_t *dst_blk = result + static_cast<size_t>(blk) * m;
      for (uint32_t d = 0; d < impl_->nr_dpus; ++d) {
        const uint32_t global_row_start = d * impl_->rows_per_dpu;
        if (global_row_start >= m) {
          break;
        }
        const uint32_t local_rows =
            std::min(impl_->rows_per_dpu, m - global_row_start);
        const uint32_t *src = impl_->packed_C.data() +
                              static_cast<size_t>(d) * elems_C +
                              static_cast<size_t>(blk) * impl_->max_rows;
        std::memcpy(dst_blk + global_row_start, src,
                    static_cast<size_t>(local_rows) * sizeof(uint32_t));
      }
    }
  }
  impl_->last_answer_timing.pack_query_ns =
      impl_->profiler.Get(kPackQueryStage);
  impl_->last_answer_timing.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  impl_->last_answer_timing.kernel_ns = impl_->profiler.Get(kKernelStage);
  impl_->last_answer_timing.d2h_result_ns =
      impl_->profiler.Get(kD2HResultStage);
  impl_->last_answer_timing.result_reconstruct_ns =
      impl_->profiler.Get(kResultReconstructStage);
  impl_->last_answer_timing.unpack_result_ns =
      impl_->profiler.Get(kUnpackStage);

  return impl_->unpack_buffer;
}

bool PimContext::PackedResultMatches(
    const std::vector<uint32_t> &packed_result,
    const std::vector<uint32_t> &expected_result, size_t *mismatch_index,
    uint32_t *packed_value, uint32_t *expected_value) const {
  if (!impl_->matrix_loaded) {
    throw std::runtime_error("PimContext: matrix not loaded");
  }

  const uint32_t s = impl_->s_blocks;
  const uint32_t m = impl_->m_rows;
  const size_t elems_C = impl_->elems_C_per_dpu;
  const size_t packed_needed = static_cast<size_t>(impl_->nr_dpus) * elems_C;
  const size_t expected_needed = static_cast<size_t>(s) * m;
  if (packed_result.size() < packed_needed ||
      expected_result.size() < expected_needed) {
    if (mismatch_index)
      *mismatch_index = static_cast<size_t>(-1);
    return false;
  }

  for (uint32_t blk = 0; blk < s; ++blk) {
    for (uint32_t row = 0; row < m; ++row) {
      const uint32_t d = row / impl_->rows_per_dpu;
      if (d >= impl_->nr_dpus)
        continue;
      const uint32_t local_row = row - d * impl_->rows_per_dpu;
      const uint32_t got =
          packed_result[static_cast<size_t>(d) * elems_C +
                        static_cast<size_t>(blk) * impl_->max_rows + local_row];
      const size_t idx = static_cast<size_t>(blk) * m + row;
      const uint32_t exp = expected_result[idx];
      if (got != exp) {
        if (mismatch_index)
          *mismatch_index = idx;
        if (packed_value)
          *packed_value = got;
        if (expected_value)
          *expected_value = exp;
        return false;
      }
    }
  }
  return true;
}

PimAnswerTiming PimContext::LastAnswerTiming() const {
  return impl_->last_answer_timing;
}

uint32_t PimContext::NumDpus() const { return impl_->nr_dpus; }
bool PimContext::IsLoaded() const { return impl_->matrix_loaded; }

} // namespace emvp

#else // !ENABLE_PIM

namespace emvp {

struct PimContext::Impl {};

PimContext::PimContext(uint32_t, const char *) {
  throw std::runtime_error(
      "PIM support not compiled. Rebuild with -DENABLE_PIM=ON");
}

PimContext::~PimContext() = default;
PimContext::PimContext(PimContext &&) noexcept = default;
PimContext &PimContext::operator=(PimContext &&) noexcept = default;

void PimContext::LoadMatrix(const Matrix &, uint32_t, uint32_t) {}

std::vector<uint32_t> PimContext::Answer(const uint32_t *) const { return {}; }

std::vector<uint32_t> PimContext::AnswerPacked(const uint32_t *) const {
  return {};
}

bool PimContext::PackedResultMatches(const std::vector<uint32_t> &,
                                     const std::vector<uint32_t> &, size_t *,
                                     uint32_t *, uint32_t *) const {
  return false;
}

PimAnswerTiming PimContext::LastAnswerTiming() const { return {}; }

uint32_t PimContext::NumDpus() const { return 0; }
bool PimContext::IsLoaded() const { return false; }

} // namespace emvp

#endif
