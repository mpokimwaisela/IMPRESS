#include "pim_accelerator.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "dpu/common.h"
#include "profiler.h"
#include "rns.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef ENABLE_PIM

extern "C" {
#include <dpu.h>
}

namespace emvp {

// Type alias for compatibility with DPU-side struct
using rns_modulus_info_t = RnsModulusInfo;

static uint32_t ceil_div(uint32_t num, uint32_t den) {
  return (num + den - 1u) / den;
}

static uint32_t GetEnvPositiveU32(const char* name) {
  if (name == nullptr || name[0] == '\0') {
    return 0u;
  }
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return 0u;
  }
  char* end = nullptr;
  const unsigned long value = std::strtoul(raw, &end, 10);
  if (end == raw || (end != nullptr && *end != '\0') || value == 0ul ||
      value > static_cast<unsigned long>(std::numeric_limits<uint32_t>::max())) {
    throw std::runtime_error(std::string("Invalid value for ") + name +
                             ": " + raw);
  }
  return static_cast<uint32_t>(value);
}

static std::string GetEnvString(const char* name) {
  if (name == nullptr || name[0] == '\0') {
    return {};
  }
  const char* raw = std::getenv(name);
  if (raw == nullptr) {
    return {};
  }
  return std::string(raw);
}

static bool GetEnvFlag(const char* name) {
  const std::string raw = GetEnvString(name);
  return raw == "1" || raw == "true" || raw == "TRUE" || raw == "on" ||
         raw == "ON" || raw == "yes" || raw == "YES";
}

static std::filesystem::path TryResolveExecutablePath() {
#if defined(__linux__)
  std::error_code ec;
  const auto exe_path = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec) {
    return exe_path;
  }
#endif
  return {};
}

static void AddBinaryCandidate(std::vector<std::filesystem::path>* candidates,
                               const std::filesystem::path& path) {
  if (path.empty()) {
    return;
  }
  const auto normalized = path.lexically_normal();
  if (std::find(candidates->begin(), candidates->end(), normalized) ==
      candidates->end()) {
    candidates->push_back(normalized);
  }
}

static std::string ResolveDpuBinaryPath(const char* requested_binary) {
  namespace fs = std::filesystem;

  const fs::path requested =
      (requested_binary != nullptr && requested_binary[0] != '\0')
          ? fs::path(requested_binary)
          : fs::path("dpu_gemv.bin");

  std::vector<fs::path> candidates;
  if (requested.is_absolute()) {
    AddBinaryCandidate(&candidates, requested);
  } else {
    std::error_code cwd_ec;
    AddBinaryCandidate(&candidates, fs::current_path(cwd_ec) / requested);

    const fs::path exe_path = TryResolveExecutablePath();
    if (!exe_path.empty()) {
      const fs::path exe_dir = exe_path.parent_path();
      AddBinaryCandidate(&candidates, exe_dir / requested);
      AddBinaryCandidate(&candidates, exe_dir.parent_path() / requested);
      AddBinaryCandidate(&candidates, exe_dir / requested.filename());
      AddBinaryCandidate(&candidates, exe_dir.parent_path() / requested.filename());
    }
  }

  for (const auto& candidate : candidates) {
    std::error_code ec;
    if (fs::exists(candidate, ec) && fs::is_regular_file(candidate, ec)) {
      const auto absolute = fs::absolute(candidate, ec);
      return ec ? candidate.string() : absolute.string();
    }
  }

  std::string message =
      "PimContext: could not locate DPU binary '" + requested.string() + "'";
  if (!candidates.empty()) {
    message += ". Checked:";
    for (const auto& candidate : candidates) {
      message += " " + candidate.string();
    }
  }
  throw std::runtime_error(message);
}

static uint32_t round_up_multiple(uint32_t v, uint32_t mul) {
  return ((v + mul - 1u) / mul) * mul;
}

static constexpr uint32_t kRnsPack8Rows = 8u;
static constexpr uint32_t kRnsPack8TaskletBudgetBytes = 2048u;
static constexpr uint32_t kRnsPack8SeqreadCacheBytes = 1024u;
static constexpr uint32_t kRnsPack8SeqreadDlogLogTableBytes = 256u;
static constexpr uint32_t kRnsPack8SeqreadDlogExpTableBytes = 512u;
static constexpr uint32_t kRnsPack8SeqreadDlogTranslatedBytes = 0u;
static constexpr uint32_t kRnsPack8SeqreadDlogTableBytesPerResidue =
    kRnsPack8SeqreadDlogLogTableBytes + kRnsPack8SeqreadDlogExpTableBytes;
static constexpr uint32_t kRnsPack8SeqreadDlogNrTasklets = 16u;
static constexpr uint32_t kDpuWramUsableBytes = 63488u;
static constexpr uint32_t kRnsSeqreadAlignElems = 8u;
enum class KernelMode {
  kStandard = 0,
  kRnsPack8Seqread = 1,
  kRnsPack8SeqreadDlog = 3,
};

static bool IsRnsKernelBinary(const char *binary_path) {
  if (binary_path == nullptr) return false;
  // DetectKernelMode checks the dlog variant before this one, so a broad
  // substring match on "dpu_gemv_rns" here is safe and covers the default
  // binary plus the tasklet-sweep (_tN) and perf variants.
  return std::string(binary_path).find("dpu_gemv_rns") != std::string::npos;
}

static bool IsRnsPack8SeqreadDlogKernelBinary(const char *binary_path) {
  return binary_path != nullptr &&
         std::string(binary_path).find("dpu_gemv_rns_dlog") !=
             std::string::npos;
}

static bool IsRnsKernelMode(KernelMode mode) {
  return mode == KernelMode::kRnsPack8Seqread ||
         mode == KernelMode::kRnsPack8SeqreadDlog;
}

static bool UsesPlainU32Packing(KernelMode mode) {
  return mode == KernelMode::kStandard;
}

static bool UsesPack8RnsLayout(KernelMode mode) {
  return mode == KernelMode::kRnsPack8Seqread ||
         mode == KernelMode::kRnsPack8SeqreadDlog;
}

static uint32_t ColumnAlignElemsForMode(KernelMode mode) {
  if (mode == KernelMode::kRnsPack8Seqread) {
    return kRnsSeqreadAlignElems;
  }
  if (mode == KernelMode::kRnsPack8SeqreadDlog) {
    return kRnsSeqreadAlignElems;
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
  if (IsRnsPack8SeqreadDlogKernelBinary(binary_path)) {
    return KernelMode::kRnsPack8SeqreadDlog;
  }
  if (IsRnsKernelBinary(binary_path)) {
    return KernelMode::kRnsPack8Seqread;
  }
  return KernelMode::kStandard;
}

static uint32_t PowModU32(uint32_t base, uint32_t exp, uint32_t mod) {
  uint64_t result = 1u;
  uint64_t cur = base % mod;
  while (exp != 0u) {
    if ((exp & 1u) != 0u) {
      result = (result * cur) % mod;
    }
    cur = (cur * cur) % mod;
    exp >>= 1u;
  }
  return static_cast<uint32_t>(result);
}

static std::vector<uint32_t> FactorizeUnique(uint32_t n) {
  std::vector<uint32_t> factors;
  for (uint32_t p = 2u; p * p <= n; ++p) {
    if ((n % p) != 0u) {
      continue;
    }
    factors.push_back(p);
    while ((n % p) == 0u) {
      n /= p;
    }
  }
  if (n > 1u) {
    factors.push_back(n);
  }
  return factors;
}

static uint32_t FindPrimitiveRootPrime(uint32_t prime_modulus) {
  if (prime_modulus == 2u) {
    return 1u;
  }
  const uint32_t order = prime_modulus - 1u;
  const std::vector<uint32_t> factors = FactorizeUnique(order);
  for (uint32_t g = 2u; g < prime_modulus; ++g) {
    bool ok = true;
    for (uint32_t factor : factors) {
      if (PowModU32(g, order / factor, prime_modulus) == 1u) {
        ok = false;
        break;
      }
    }
    if (ok) {
      return g;
    }
  }
  throw std::runtime_error("PimContext: failed to find primitive root.");
}

static std::vector<uint8_t> BuildRnsPrimeDlogTables(const RnsBasis& basis) {
  std::vector<uint8_t> bytes;
  bytes.resize(basis.metadata.size() *
               kRnsPack8SeqreadDlogTableBytesPerResidue, 0u);
  for (size_t i = 0; i < basis.metadata.size(); ++i) {
    const uint32_t modulus = basis.metadata[i].modulus;
    if (modulus < 2u) {
      throw std::runtime_error("PimContext: invalid RNS prime modulus.");
    }
    uint8_t* log_table =
        bytes.data() + i * kRnsPack8SeqreadDlogTableBytesPerResidue;
    uint8_t* exp_table = log_table + kRnsPack8SeqreadDlogLogTableBytes;
    std::fill(log_table, log_table + kRnsPack8SeqreadDlogLogTableBytes, 0xFFu);

    if (modulus == 2u) {
      log_table[1] = 0u;
      std::fill(exp_table,
                exp_table + kRnsPack8SeqreadDlogExpTableBytes, 1u);
      continue;
    }

    const uint32_t primitive_root = FindPrimitiveRootPrime(modulus);
    const uint32_t order = modulus - 1u;
    uint32_t power = 1u;
    for (uint32_t e = 0; e < order; ++e) {
      exp_table[e] = static_cast<uint8_t>(power);
      log_table[power] = static_cast<uint8_t>(e);
      power = static_cast<uint32_t>(
          (static_cast<uint64_t>(power) * primitive_root) % modulus);
    }
    for (uint32_t e = order; e < kRnsPack8SeqreadDlogExpTableBytes; ++e) {
      exp_table[e] = exp_table[e - order];
    }
  }
  return bytes;
}

enum PimProfileStage : size_t {
  kPackQueryStage = 0,
  kH2DQueryStage = 1,
  kKernelStage = 2,
  kD2HPrepareStage = 3,
  kD2HResultStage = 4,
  kResultReconstructStage = 5,
  kUnpackStage = 6,
  kPimProfileStageCount = 7,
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
  size_t bytes_tables_per_dpu = 0;
  RnsBasis rns_basis;
  std::vector<uint8_t> rns_dlog_tables;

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
  const std::string binary_path = ResolveDpuBinaryPath(dpu_binary);
  impl_->kernel_mode = DetectKernelMode(binary_path.c_str());

  DPU_ASSERT(dpu_alloc(nr_dpus == 0 ? DPU_ALLOCATE_ALL : nr_dpus, nullptr,
                       &impl_->dpu_set));
  impl_->allocated = true;

  DPU_ASSERT(dpu_load(impl_->dpu_set, binary_path.c_str(), nullptr));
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
  impl_->bytes_tables_per_dpu = 0u;

  if (IsRnsKernelMode(impl_->kernel_mode)) {
    const bool log_wram = GetEnvFlag("EMVP_PIM_LOG_WRAM");
    impl_->rns_basis =
        (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog)
            ? RnsBasis::CreateWithMode(p, b, RnsModuliMode::kPrime)
            : RnsBasis::CreateDefault(p, b);
    {
      const auto& moduli = impl_->rns_basis.metadata;
      const size_t n_mod = moduli.size();
      std::printf("[RNS] p=%u b=%u mode=%s moduli=%zu:",
                  p, b,
                  (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog)
                      ? "prime"
                      : "coprime",
                  n_mod);
      for (const auto& info : moduli) {
        std::printf(" %u", static_cast<unsigned>(info.modulus));
      }
      std::printf("\n");

      const size_t total_elems = static_cast<size_t>(m) * n;
      const double native_mib =
          static_cast<double>(total_elems * sizeof(uint32_t)) / (1024.0 * 1024.0);
      const double rns_mib =
          static_cast<double>(total_elems * n_mod) / (1024.0 * 1024.0);
      const double per_dpu_rns_mib =
          static_cast<double>(impl_->elems_A_per_dpu * n_mod) /
          (1024.0 * 1024.0);
      std::printf("[RNS] encoded matrix: %u x %u = %zu elems\n", m, n,
                  total_elems);
      std::printf(
          "[RNS] size: native(u32)=%.2f MiB  rns(%zu bytes/elem)=%.2f MiB  "
          "expansion=%.2fx\n",
          native_mib, n_mod, rns_mib,
          static_cast<double>(n_mod) / sizeof(uint32_t));
      std::printf("[RNS] per-DPU matrix (with padding): %.2f MiB across %u DPUs\n",
                  per_dpu_rns_mib, impl_->nr_dpus);
    }
    if (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog) {
      impl_->rns_dlog_tables = BuildRnsPrimeDlogTables(impl_->rns_basis);
    } else {
      impl_->rns_dlog_tables.clear();
    }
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
    if (impl_->kernel_mode == KernelMode::kRnsPack8Seqread) {
      // RNS seqread kernel streams B vectors efficiently; no WRAM check needed
    } else if (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog) {
      impl_->bytes_tables_per_dpu =
          impl_->rns_basis.metadata.size() *
          kRnsPack8SeqreadDlogTableBytesPerResidue;
      const uint32_t shared_bytes = static_cast<uint32_t>(
          impl_->rns_basis.metadata.size() *
          kRnsPack8SeqreadDlogExpTableBytes);
      const uint32_t per_tasklet_bytes =
          kRnsPack8SeqreadCacheBytes + n_size_pad +
          static_cast<uint32_t>(impl_->bytes_meta_per_dpu) +
          kRnsPack8SeqreadDlogTranslatedBytes + 64u;
      const uint32_t total_wram =
          shared_bytes +
          kRnsPack8SeqreadDlogNrTasklets * per_tasklet_bytes;
      if (log_wram) {
        std::fprintf(stderr,
                     "[WRAM] rns_dlog per_tasklet=%u shared=%u total=%u limit=%u n_size_pad=%u meta=%zu tables=%zu\n",
                     per_tasklet_bytes, shared_bytes, total_wram,
                     kDpuWramUsableBytes, n_size_pad, impl_->bytes_meta_per_dpu,
                     impl_->bytes_tables_per_dpu);
      }
      if (total_wram > kDpuWramUsableBytes) {
        throw std::runtime_error(
            "PimContext: rns_dlog WRAM use (" +
            std::to_string(total_wram) +
            " bytes) exceeds usable WRAM budget (" +
            std::to_string(kDpuWramUsableBytes) +
            " bytes). Reduce b or use another kernel.");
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
  if (IsRnsKernelMode(impl_->kernel_mode)) {
    bytes_per_dpu =
        ((bytes_per_dpu + 7u) & ~static_cast<size_t>(7u)) +
        impl_->bytes_meta_per_dpu + impl_->bytes_tables_per_dpu;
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
  const uint32_t pad_value = 0u;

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
        static_cast<size_t>(impl_->nr_dpus) * impl_->bytes_A_per_dpu,
        (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog) ? 0xFFu : 0u);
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
      const uint8_t *dlog_log_table =
          (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog)
              ? impl_->rns_dlog_tables.data() +
                    plane * kRnsPack8SeqreadDlogTableBytesPerResidue
              : nullptr;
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
            const uint8_t value = static_cast<uint8_t>(src[j] % mod);
            dst_group[static_cast<size_t>(j) * 8u + lane] =
                (dlog_log_table != nullptr) ? dlog_log_table[value] : value;
          }
        }
      } else {
        for (uint32_t lr = 0; lr < local_rows; ++lr) {
          const uint32_t *src = src_blk + static_cast<size_t>(lr) * b;
          uint8_t *dst = dst_blk + static_cast<size_t>(lr) * n_size_pad;
          for (uint32_t j = 0; j < b; ++j) {
            const uint8_t value = static_cast<uint8_t>(src[j] % mod);
            dst[j] = (dlog_log_table != nullptr) ? dlog_log_table[value] : value;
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
          CopyU32Vectorized(dst, src, b);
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

  if (IsRnsKernelMode(impl_->kernel_mode)) {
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

    if (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog) {
      DPU_ASSERT(dpu_broadcast_to(
          impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
          static_cast<uint32_t>(meta_offset + impl_->bytes_meta_per_dpu),
          impl_->rns_dlog_tables.data(), impl_->bytes_tables_per_dpu,
          DPU_XFER_DEFAULT));
    }
  }

  impl_->matrix_loaded = true;

  // Warm the full online path once during preload so first-query runtime
  // initialization does not pollute measured search latency.
  {
    std::vector<uint32_t> warmup_query(static_cast<size_t>(s) * b, 0u);
    (void)Answer(warmup_query.data());
    impl_->profiler.Reset();
    impl_->last_answer_timing = {};
  }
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
      std::fill(impl_->packed_B_rns.begin(), impl_->packed_B_rns.end(),
                (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog)
                    ? 0xFFu
                    : 0u);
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
        const uint8_t* dlog_log_table =
            (impl_->kernel_mode == KernelMode::kRnsPack8SeqreadDlog)
                ? impl_->rns_dlog_tables.data() +
                      plane * kRnsPack8SeqreadDlogTableBytesPerResidue
                : nullptr;
        uint8_t *dst = impl_->packed_B_rns.data() +
                       ((plane * static_cast<size_t>(s) + blk) * n_size_pad);
        const uint32_t *src = query_vec + static_cast<size_t>(blk) * b;
        for (uint32_t j = 0; j < b; ++j) {
          const uint8_t value = static_cast<uint8_t>(src[j] % mod);
          dst[j] = (dlog_log_table != nullptr) ? dlog_log_table[value] : value;
        }
      }
    } else {
      uint32_t *packed_B = impl_->packed_B.data();
      if (UsesPlainU32Packing(impl_->kernel_mode) && n_size_pad == b) {
        CopyU32Vectorized(packed_B, query_vec, static_cast<size_t>(n_size_pad) * s);
        goto packed_query_ready;
      }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (uint32_t blk = 0; blk < s; ++blk) {
        CopyU32Vectorized(packed_B + static_cast<size_t>(blk) * n_size_pad,
                          query_vec + static_cast<size_t>(blk) * b, b);
      }
    }
  }
packed_query_ready:

  // Broadcast B once to all DPUs (after matrix A).
  {
    Profiler::ScopedTimer timer(impl_->profiler, kH2DQueryStage);
    const uint32_t query_base_offset =
        static_cast<uint32_t>(impl_->bytes_A_per_dpu);
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                query_base_offset,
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
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HPrepareStage);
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
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HResultStage);
    const size_t result_offset =
        impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu;
    DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_FROM_DPU,
                             DPU_MRAM_HEAP_POINTER_NAME,
                             result_offset,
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
  const auto total_start = std::chrono::high_resolution_clock::now();
  RunAnswerImpl(query_vec, true);
  impl_->last_answer_timing.total_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::high_resolution_clock::now() - total_start)
          .count());
  impl_->last_answer_timing.pack_query_ns =
      impl_->profiler.Get(kPackQueryStage);
  impl_->last_answer_timing.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  impl_->last_answer_timing.kernel_ns = impl_->profiler.Get(kKernelStage);
  impl_->last_answer_timing.d2h_prepare_ns =
      impl_->profiler.Get(kD2HPrepareStage);
  impl_->last_answer_timing.d2h_result_ns =
      impl_->profiler.Get(kD2HResultStage);
  impl_->last_answer_timing.result_reconstruct_ns =
      impl_->profiler.Get(kResultReconstructStage);
  impl_->last_answer_timing.unpack_result_ns =
      impl_->profiler.Get(kUnpackStage);
  return impl_->packed_C;
}

const std::vector<uint32_t>& PimContext::AnswerView(const uint32_t *query_vec) const {
  const auto total_start = std::chrono::high_resolution_clock::now();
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
  impl_->last_answer_timing.total_ns = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::high_resolution_clock::now() - total_start)
          .count());
  impl_->last_answer_timing.pack_query_ns =
      impl_->profiler.Get(kPackQueryStage);
  impl_->last_answer_timing.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  impl_->last_answer_timing.kernel_ns = impl_->profiler.Get(kKernelStage);
  impl_->last_answer_timing.d2h_prepare_ns =
      impl_->profiler.Get(kD2HPrepareStage);
  impl_->last_answer_timing.d2h_result_ns =
      impl_->profiler.Get(kD2HResultStage);
  impl_->last_answer_timing.result_reconstruct_ns =
      impl_->profiler.Get(kResultReconstructStage);
  impl_->last_answer_timing.unpack_result_ns =
      impl_->profiler.Get(kUnpackStage);

  return impl_->unpack_buffer;
}


std::vector<uint32_t> PimContext::Answer(const uint32_t *query_vec) const {
  return AnswerView(query_vec);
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

std::vector<uint32_t> PimContext::RnsModuli() const {
  std::vector<uint32_t> moduli;
  moduli.reserve(impl_->rns_basis.metadata.size());
  for (const auto& info : impl_->rns_basis.metadata) {
    moduli.push_back(info.modulus);
  }
  return moduli;
}

uint32_t PimContext::NumDpus() const { return impl_->nr_dpus; }
bool PimContext::IsLoaded() const { return impl_->matrix_loaded; }

PimProfileCounters PimContext::ReadProfileCounters(uint32_t nr_tasklets) const {
  PimProfileCounters out;
  if (nr_tasklets == 0 || impl_->nr_dpus == 0) {
    return out;
  }

  const size_t bytes = static_cast<size_t>(nr_tasklets) * sizeof(uint64_t);
  std::vector<uint64_t> cycles(nr_tasklets);
  std::vector<uint64_t> mram_r(nr_tasklets);
  std::vector<uint64_t> mram_w(nr_tasklets);
  std::vector<uint64_t> macs(nr_tasklets);

  uint64_t sum_cycles = 0, sum_r = 0, sum_w = 0, sum_m = 0;

  uint32_t di = 0;
  struct dpu_set_t dpu;
  DPU_FOREACH(impl_->dpu_set, dpu, di) {
    DPU_ASSERT(dpu_copy_from(dpu, "PROF_cycles", 0, cycles.data(), bytes));
    DPU_ASSERT(dpu_copy_from(dpu, "PROF_mram_read_bytes", 0, mram_r.data(), bytes));
    DPU_ASSERT(dpu_copy_from(dpu, "PROF_mram_write_bytes", 0, mram_w.data(), bytes));
    DPU_ASSERT(dpu_copy_from(dpu, "PROF_mac_count", 0, macs.data(), bytes));

    uint64_t cmax = 0, racc = 0, wacc = 0, macc = 0;
    for (uint32_t t = 0; t < nr_tasklets; ++t) {
      if (cycles[t] > cmax) cmax = cycles[t];
      racc += mram_r[t];
      wacc += mram_w[t];
      macc += macs[t];
    }
    sum_cycles += cmax;
    sum_r += racc;
    sum_w += wacc;
    sum_m += macc;
  }

  const uint64_t n = static_cast<uint64_t>(impl_->nr_dpus);
  out.cycles = sum_cycles / n;
  out.mram_read_bytes = sum_r / n;
  out.mram_write_bytes = sum_w / n;
  out.mac_count = sum_m / n;
  return out;
}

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

const std::vector<uint32_t>& PimContext::AnswerView(const uint32_t *) const {
  static const std::vector<uint32_t> empty;
  return empty;
}

std::vector<uint32_t> PimContext::Answer(const uint32_t *query_vec) const {
  return AnswerView(query_vec);
}

std::vector<uint32_t> PimContext::AnswerPacked(const uint32_t *) const {
  return {};
}

bool PimContext::PackedResultMatches(const std::vector<uint32_t> &,
                                     const std::vector<uint32_t> &, size_t *,
                                     uint32_t *, uint32_t *) const {
  return false;
}

PimAnswerTiming PimContext::LastAnswerTiming() const { return {}; }
std::vector<uint32_t> PimContext::RnsModuli() const { return {}; }
PimProfileCounters PimContext::ReadProfileCounters(uint32_t) const { return {}; }

uint32_t PimContext::NumDpus() const { return 0; }
bool PimContext::IsLoaded() const { return false; }

} // namespace emvp

#endif
