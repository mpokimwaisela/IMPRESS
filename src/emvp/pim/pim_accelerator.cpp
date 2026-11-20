#include "pim_accelerator.h"

#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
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
#include <dpu_management.h>
}

namespace emvp {

using rns_modulus_info_t = RnsModulusInfo;

static uint32_t ceil_div(uint32_t num, uint32_t den) {
  return (num + den - 1u) / den;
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
static constexpr uint32_t kRnsSeqreadAlignElems = 8u;
// The RNS kernel (selected by binary name) stores 8-row packed residues and
// needs 8-element row/column alignment; the native kernels need 8-byte
// (2-element) alignment.
static bool IsRnsKernelBinary(const std::string &binary_path) {
  return binary_path.find("dpu_gemv_rns") != std::string::npos;
}

// uint16 matrix kernel (dpu_gemv_fermat16): A stored in 16 bits, the rare
// value 65536 (= -1 mod p) stored as 0 and corrected on the host.
static bool IsU16KernelBinary(const std::string &binary_path) {
  return binary_path.find("dpu_gemv_fermat16") != std::string::npos;
}

static uint32_t ColumnAlignElems(bool is_rns, bool is_u16 = false) {
  if (is_u16) return 4u;  // 8-byte MRAM rows of uint16 values
  return is_rns ? kRnsSeqreadAlignElems : 8u / sizeof(uint32_t);
}

static uint32_t RowAlignElems(bool is_rns) {
  return is_rns ? kRnsPack8Rows : 8u / sizeof(uint32_t);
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
  bool is_rns = false;
  // dpu_gemv_rns_crt: RNS inputs, but the DPU reconstructs each output mod p
  // (uint32 results, no host CRT).
  bool rns_dpu_crt = false;
  bool is_u16 = false;
  // dpu_gemv_fermat16_batch: BATCH_SIZE queries per launch (AnswerBatchView).
  bool is_batch = false;
  mutable std::vector<uint32_t> packed_B_batch;
  mutable std::vector<uint32_t> packed_C_batch;
  mutable std::vector<uint32_t> batch_out;
  // uint16 kernel: per matrix value 65536, the packed_C index of its output
  // and the query index whose value must be subtracted.
  std::vector<uint64_t> u16_fix_c;
  std::vector<uint32_t> u16_fix_q;

  // Layout params cached from LoadMatrix
  uint32_t m_rows = 0;
  uint32_t s_blocks = 0;
  uint32_t b_cols = 0;
  uint32_t p_mod = 0;

  uint32_t rows_per_dpu = 0;
  // Rows held by each physical DPU (start, count). DPUs listed in
  // EMVP_PIM_SKIP_DPUS (comma-separated logical indices) get no rows.
  std::vector<uint32_t> dpu_row_start;
  std::vector<uint32_t> dpu_rows;
  // Blocks held by each DPU (start, real count). Row layout (EMVP_PIM_SPLIT=
  // rows): every DPU holds all s blocks of its rows, so the whole query is
  // broadcast to every DPU. Block layout (default): DPUs form G groups, group
  // g holds blocks [g*Bl, (g+1)*Bl) of its rows, and each DPU receives only
  // those Bl query blocks. Every DPU allocates Bl = blocks_per_dpu blocks (the
  // last group's missing blocks stay zero), so the kernels (RNS included)
  // are unchanged.
  bool split_blocks = false;
  uint32_t blocks_per_dpu = 0;
  uint32_t block_groups = 1;
  std::vector<uint32_t> dpu_blk_start;
  std::vector<uint32_t> dpu_blks;
  uint32_t max_rows = 0;
  uint32_t n_size_pad = 0;

  size_t elems_A_per_dpu = 0;
  size_t elems_C_per_dpu = 0;
  size_t bytes_A_per_dpu = 0;
  size_t bytes_B_per_dpu = 0;
  size_t bytes_C_per_dpu = 0;
  size_t bytes_meta_per_dpu = 0;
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
  const std::string binary_path = ResolveDpuBinaryPath(dpu_binary);
  impl_->is_rns = IsRnsKernelBinary(binary_path);
  impl_->rns_dpu_crt =
      binary_path.find("dpu_gemv_rns_crt") != std::string::npos;
  impl_->is_u16 = IsU16KernelBinary(binary_path);
  impl_->is_batch = binary_path.find("dpu_gemv_fermat16_batch") != std::string::npos;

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
  LoadMatrix(encoded_matrix.data.data(), encoded_matrix.rows, encoded_matrix.cols, s, p);
}

void PimContext::LoadMatrix(const uint32_t *matrix_data, uint32_t rows,
                            uint32_t cols, uint32_t s, uint32_t p) {
  const uint32_t m = rows;
  const uint32_t n = cols;
  const uint32_t b = n / s;

  const uint32_t col_align_elems =
      ColumnAlignElems(impl_->is_rns, impl_->is_u16);
  const uint32_t row_align_elems = RowAlignElems(impl_->is_rns);
  const uint32_t n_size_pad = round_up_multiple(b, col_align_elems);

  // Optional DPU exclusion (e.g. a device known to compute wrong results):
  // excluded DPUs receive no rows; the others share all rows evenly.
  // EMVP_PIM_SKIP_DPUS lists physical DPUs as rank.slice.member (stable under
  // any allocation size) or logical indices of this allocation.
  std::vector<bool> skip(impl_->nr_dpus, false);
  if (const char *env = std::getenv("EMVP_PIM_SKIP_DPUS")) {
    std::vector<std::string> physical(impl_->nr_dpus);
    {
      struct dpu_set_t d;
      uint32_t i;
      DPU_FOREACH(impl_->dpu_set, d, i) {
        struct dpu_t *t = dpu_from_set(d);
        // The rank id carries the backend in its top bits; keep the index.
        const unsigned rank = static_cast<unsigned>(dpu_get_rank_id(dpu_get_rank(t))) & 0xFFFu;
        physical[i] = std::to_string(rank) + "." + std::to_string(dpu_get_slice_id(t)) + "." +
                      std::to_string(dpu_get_member_id(t));
      }
    }
    std::string list(env);
    size_t pos = 0;
    while (pos < list.size()) {
      const size_t comma = list.find(',', pos);
      const std::string item = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      if (item.find('.') != std::string::npos) {
        for (uint32_t i = 0; i < impl_->nr_dpus; ++i) {
          if (physical[i] == item) skip[i] = true;
        }
      } else if (!item.empty()) {
        const unsigned long idx = std::stoul(item);
        if (idx < impl_->nr_dpus) skip[idx] = true;
      }
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  const uint32_t active_dpus = static_cast<uint32_t>(
      std::count(skip.begin(), skip.end(), false));
  if (active_dpus == 0u) {
    throw std::runtime_error("PimContext: EMVP_PIM_SKIP_DPUS excludes every DPU");
  }
  // Layout: R row parts x G block groups over the active DPUs. The block
  // layout (G > 1, chosen below) is the default; EMVP_PIM_SPLIT=rows keeps the
  // row layout (G = 1: every DPU holds all blocks, the query is broadcast).
  const char *split_env = std::getenv("EMVP_PIM_SPLIT");
  const bool want_blocks = split_env == nullptr || std::string(split_env) != "rows";
  uint32_t groups = 1u, row_parts = active_dpus;
  if (want_blocks && std::getenv("EMVP_PIM_GROUPS")) {
    // Explicit group count (experiments): G groups, as many row parts as fit.
    groups = std::max(1u, std::min({static_cast<uint32_t>(std::atoi(std::getenv("EMVP_PIM_GROUPS"))),
                                    active_dpus, s}));
    row_parts = active_dpus / groups;
  } else if (want_blocks) {
    // Among layouts within 3% of the least per-DPU work (blocks x rows), take
    // the one with about EMVP_PIM_TARGET_ROWS (256) rows per DPU: fewer rows
    // means larger query slices to send, many more rows slow the kernel
    // (measured on the MS MARCO shape: 42 groups x 282 rows was fastest).
    const char *target_env = std::getenv("EMVP_PIM_TARGET_ROWS");
    const int64_t target_rows = target_env ? std::atoll(target_env) : 256;
    auto layout = [&](uint32_t r) {
      const uint32_t g = std::min(active_dpus / r, s);
      const uint64_t rows = round_up_multiple(ceil_div(m, r), row_align_elems);
      return std::make_pair(g, static_cast<uint64_t>(ceil_div(s, g)) * rows);
    };
    uint64_t least = UINT64_MAX;
    for (uint32_t r = 1; r <= active_dpus; ++r) least = std::min(least, layout(r).second);
    int64_t best_gap = INT64_MAX;
    for (uint32_t r = 1; r <= active_dpus; ++r) {
      const auto [g, work] = layout(r);
      if (work * 100 > least * 103) continue;
      const int64_t gap = std::llabs(static_cast<int64_t>(ceil_div(m, r)) - target_rows);
      if (gap < best_gap || (gap == best_gap && g > groups)) {
        best_gap = gap;
        groups = g;
        row_parts = r;
      }
    }
  }
  impl_->split_blocks = groups > 1u;
  impl_->block_groups = groups;
  impl_->blocks_per_dpu = ceil_div(s, groups);
  const uint32_t rows_per_dpu = ceil_div(m, row_parts);
  impl_->dpu_row_start.assign(impl_->nr_dpus, m);
  impl_->dpu_rows.assign(impl_->nr_dpus, 0u);
  impl_->dpu_blk_start.assign(impl_->nr_dpus, 0u);
  impl_->dpu_blks.assign(impl_->nr_dpus, 0u);
  for (uint32_t d = 0, a = 0; d < impl_->nr_dpus; ++d) {
    if (skip[d]) continue;
    const uint32_t idx = a++;
    const uint32_t g = idx / row_parts, r = idx % row_parts;
    if (g >= groups) continue;  // DPUs beyond G x R stay idle
    const uint32_t start = r * rows_per_dpu;
    const uint32_t blk_start = g * impl_->blocks_per_dpu;
    impl_->dpu_row_start[d] = std::min(start, m);
    impl_->dpu_rows[d] = start < m ? std::min(rows_per_dpu, m - start) : 0u;
    impl_->dpu_blk_start[d] = std::min(blk_start, s);
    impl_->dpu_blks[d] =
        blk_start < s ? std::min(impl_->blocks_per_dpu, s - blk_start) : 0u;
    if (impl_->dpu_blks[d] == 0u) impl_->dpu_rows[d] = 0u;
  }
  if (impl_->split_blocks) {
    std::printf("PIM: block layout: %u groups x %u row parts, %u blocks x %u rows per DPU\n",
                groups, row_parts, impl_->blocks_per_dpu, rows_per_dpu);
  }
  const uint32_t max_rows =
      std::max(row_align_elems,
               round_up_multiple(rows_per_dpu, row_align_elems));

  const uint32_t bl = impl_->blocks_per_dpu;   // s in the row layout
  const size_t elems_A = static_cast<size_t>(bl) * max_rows * n_size_pad;
  const size_t elems_B = static_cast<size_t>(bl) * n_size_pad;
  const size_t elems_C = static_cast<size_t>(bl) * max_rows;

  // Store layout for Answer()
  impl_->m_rows = m;
  impl_->s_blocks = s;
  impl_->b_cols = b;
  impl_->p_mod = p;
  impl_->rows_per_dpu = rows_per_dpu;
  impl_->max_rows = max_rows;
  impl_->n_size_pad = n_size_pad;
  impl_->elems_A_per_dpu = elems_A;
  impl_->elems_C_per_dpu = elems_C;
  impl_->bytes_meta_per_dpu = 0u;

  if (impl_->is_rns) {
    impl_->rns_basis = RnsBasis::CreateCentered(p, b);
    {
      const auto& moduli = impl_->rns_basis.metadata;
      const size_t n_mod = moduli.size();
      std::printf("[RNS] p=%u b=%u moduli=%zu:", p, b, n_mod);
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
    impl_->bytes_A_per_dpu =
        elems_A * impl_->rns_basis.metadata.size() * sizeof(uint8_t);
    impl_->bytes_B_per_dpu =
        elems_B * impl_->rns_basis.metadata.size() * sizeof(uint8_t);
    impl_->bytes_C_per_dpu =
        impl_->rns_dpu_crt
            ? elems_C * sizeof(uint32_t)
            : elems_C * impl_->rns_basis.metadata.size() * sizeof(uint8_t);
    impl_->bytes_meta_per_dpu =
        impl_->rns_dpu_crt
            ? round_up_multiple(static_cast<uint32_t>(sizeof(rns_crt_meta_t)), 8u)
            : round_up_multiple(
            static_cast<uint32_t>(impl_->rns_basis.metadata.size() *
                                  sizeof(rns_modulus_info_t)),
            8u);
  } else {
    impl_->bytes_A_per_dpu =
        elems_A * (impl_->is_u16 ? sizeof(uint16_t) : sizeof(uint32_t));
    impl_->bytes_B_per_dpu = elems_B * sizeof(uint32_t);
    impl_->bytes_C_per_dpu = elems_C * sizeof(uint32_t);
  }

  // Check MRAM capacity (62 MiB soft limit per DPU)
  size_t bytes_per_dpu =
      impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu + impl_->bytes_C_per_dpu;
  if (impl_->is_rns) {
    bytes_per_dpu =
        ((bytes_per_dpu + 7u) & ~static_cast<size_t>(7u)) +
        impl_->bytes_meta_per_dpu;
  }
  if (impl_->is_batch) {   // B: kMaxBatch / 2 query pairs, C: kMaxBatch results
    bytes_per_dpu = impl_->bytes_A_per_dpu +
                    static_cast<size_t>(kMaxBatch) *
                        (impl_->bytes_B_per_dpu + impl_->bytes_C_per_dpu);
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
    const uint32_t global_row_start = impl_->dpu_row_start[d];
    const uint32_t local_rows = impl_->dpu_rows[d];

    input_args[d].n_size = b;
    input_args[d].n_size_pad = n_size_pad;
    input_args[d].nr_rows = local_rows;
    input_args[d].max_rows = max_rows;
    input_args[d].nr_blocks = bl;
    input_args[d].modulus = p;
    if (impl_->is_rns) {
      input_args[d].aux_data_0 =
          static_cast<uint32_t>(impl_->rns_basis.metadata.size());
    } else {
      input_args[d].aux_data_0 = 0u;
    }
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

  if (impl_->is_rns) {
    std::vector<uint8_t> packed_A(
        static_cast<size_t>(impl_->nr_dpus) * impl_->bytes_A_per_dpu, 0u);
    const size_t nr_planes = impl_->rns_basis.metadata.size();
    // Work items: (DPU, plane, local block); A_d is [plane][Bl][row group][n_pad][8].
    const size_t total_dpu_plane_blocks =
        static_cast<size_t>(impl_->nr_dpus) * nr_planes *
        static_cast<size_t>(bl);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (size_t dpu_plane_block = 0; dpu_plane_block < total_dpu_plane_blocks;
         ++dpu_plane_block) {
      const size_t per_dpu_work = nr_planes * static_cast<size_t>(bl);
      const uint32_t d =
          static_cast<uint32_t>(dpu_plane_block / per_dpu_work);
      const size_t plane_block =
          dpu_plane_block - static_cast<size_t>(d) * per_dpu_work;
      const size_t plane = plane_block / static_cast<size_t>(bl);
      const uint32_t lb =
          static_cast<uint32_t>(plane_block - plane * static_cast<size_t>(bl));
      const uint32_t global_row_start = impl_->dpu_row_start[d];
      const uint32_t local_rows = impl_->dpu_rows[d];
      if (local_rows == 0u || lb >= impl_->dpu_blks[d]) {
        continue;
      }
      const uint32_t blk = impl_->dpu_blk_start[d] + lb;

      uint8_t *A_d =
          packed_A.data() + static_cast<size_t>(d) * impl_->bytes_A_per_dpu;
      const uint8_t mod = impl_->rns_basis.metadata[plane].modulus;
      uint8_t *dst_blk = A_d + (plane * static_cast<size_t>(bl) + lb) *
                                   max_rows * n_size_pad;
      const uint32_t *src_blk = matrix_data +
                                static_cast<size_t>(blk) * m * b +
                                static_cast<size_t>(global_row_start) * b;

      const uint32_t row_group_stride = n_size_pad * 8u;
      for (uint32_t lr = 0; lr < local_rows; ++lr) {
        const uint32_t *src = src_blk + static_cast<size_t>(lr) * b;
        const uint32_t row_group = lr >> 3;
        const uint32_t lane = lr & 7u;
        uint8_t *dst_group =
            dst_blk + static_cast<size_t>(row_group) * row_group_stride;
        for (uint32_t j = 0; j < b; ++j) {
          const uint8_t value = CenteredResidue(src[j], p, mod);
          dst_group[static_cast<size_t>(j) * 8u + lane] = value;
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
  } else if (impl_->is_u16) {
    if (p != 65537u) {
      throw std::runtime_error("dpu_gemv_fermat16 requires p = 65537");
    }
    // Uninitialised; each DPU's slice is zeroed (padding) by its own thread
    // below, instead of one serial zero-fill of the whole buffer.
    std::unique_ptr<uint16_t[]> packed_A(
        new uint16_t[static_cast<size_t>(impl_->nr_dpus) * elems_A]);
    std::vector<std::vector<uint64_t>> fix_c(impl_->nr_dpus);
    std::vector<std::vector<uint32_t>> fix_q(impl_->nr_dpus);
    bool out_of_field = false;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t d = 0; d < impl_->nr_dpus; d++) {
      const uint32_t global_row_start = impl_->dpu_row_start[d];
      const uint32_t local_rows = impl_->dpu_rows[d];
      uint16_t *A_d = packed_A.get() + static_cast<size_t>(d) * elems_A;
      std::memset(A_d, 0, elems_A * sizeof(uint16_t));
      for (uint32_t lb = 0; lb < impl_->dpu_blks[d]; lb++) {
        const uint32_t blk = impl_->dpu_blk_start[d] + lb;
        for (uint32_t lr = 0; lr < local_rows; lr++) {
          const uint32_t *src = matrix_data +
                                static_cast<size_t>(blk) * m * b +
                                static_cast<size_t>(global_row_start + lr) * b;
          uint16_t *dst = A_d + static_cast<size_t>(lb) * max_rows * n_size_pad +
                          static_cast<size_t>(lr) * n_size_pad;
          for (uint32_t j = 0; j < b; j++) {
            const uint32_t v = src[j];
            if (__builtin_expect(v > 0xFFFFu, 0)) {
              if (v != 65536u) out_of_field = true;
              dst[j] = 0u;  // corrected on the host after the kernel
              fix_c[d].push_back(static_cast<uint64_t>(d) * elems_C +
                                 static_cast<uint64_t>(lb) * max_rows + lr);
              fix_q[d].push_back(blk * b + j);
            } else {
              dst[j] = static_cast<uint16_t>(v);
            }
          }
        }
      }
    }
    if (out_of_field) {
      throw std::runtime_error("PimContext: matrix value >= p for the uint16 kernel");
    }
    impl_->u16_fix_c.clear();
    impl_->u16_fix_q.clear();
    for (uint32_t d = 0; d < impl_->nr_dpus; d++) {
      impl_->u16_fix_c.insert(impl_->u16_fix_c.end(), fix_c[d].begin(), fix_c[d].end());
      impl_->u16_fix_q.insert(impl_->u16_fix_q.end(), fix_q[d].begin(), fix_q[d].end());
    }

    i = 0;
    DPU_FOREACH(impl_->dpu_set, dpu, i) {
      DPU_ASSERT(dpu_prepare_xfer(dpu, packed_A.get() +
                                           static_cast<size_t>(i) * elems_A));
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
      const uint32_t global_row_start = impl_->dpu_row_start[d];
      const uint32_t local_rows = impl_->dpu_rows[d];
      uint32_t *A_d = packed_A.data() + static_cast<size_t>(d) * elems_A;

      for (uint32_t lb = 0; lb < impl_->dpu_blks[d]; lb++) {
        const uint32_t blk = impl_->dpu_blk_start[d] + lb;
        for (uint32_t lr = 0; lr < local_rows; lr++) {
          const uint32_t gr = global_row_start + lr;
          const uint32_t *src = matrix_data +
                                static_cast<size_t>(blk) * m * b +
                                static_cast<size_t>(gr) * b;
          uint32_t *dst = A_d + static_cast<size_t>(lb) * max_rows * n_size_pad +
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
  if (impl_->is_rns) {
    impl_->packed_B.clear();
    impl_->packed_B_rns.assign(
        static_cast<size_t>(impl_->block_groups) * impl_->bytes_B_per_dpu, 0u);
    impl_->packed_C_rns.assign(
        static_cast<size_t>(impl_->nr_dpus) * impl_->bytes_C_per_dpu, 0u);
  } else {
    impl_->packed_B.assign(static_cast<size_t>(impl_->block_groups) * elems_B, pad_value);
    impl_->packed_B_rns.clear();
    impl_->packed_C_rns.clear();
  }

  if (impl_->is_rns) {
    size_t meta_offset = impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu +
                         impl_->bytes_C_per_dpu;
    meta_offset = (meta_offset + 7u) & ~static_cast<size_t>(7u);

    std::vector<uint8_t> meta_bytes(impl_->bytes_meta_per_dpu, 0u);
    if (impl_->rns_dpu_crt) {
      // Constants for the on-DPU Garner reconstruction (see common.h).
      const auto &basis = impl_->rns_basis;
      const size_t k = basis.metadata.size();
      if (k > RNS_CRT_MAX_RESIDUES || !basis.centered) {
        throw std::runtime_error("dpu_gemv_rns_crt: needs <= 16 centered residues");
      }
      rns_crt_meta_t meta{};
      meta.p = p;
      meta.offset_mod_p = basis.centered_offset_mod_p;
      meta.nr_residues = static_cast<uint32_t>(k);
      meta.pow32_mod_p = static_cast<uint32_t>((uint64_t{1} << 32) % p);
      auto inverse = [](uint32_t a, uint32_t m) {  // a^-1 mod m (gcd = 1)
        int64_t t = 0, new_t = 1, r = m, new_r = a % m;
        while (new_r != 0) {
          const int64_t q = r / new_r;
          std::tie(t, new_t) = std::make_pair(new_t, t - q * new_t);
          std::tie(r, new_r) = std::make_pair(new_r, r - q * new_r);
        }
        return static_cast<uint32_t>(t < 0 ? t + m : t);
      };
      for (size_t r = 0; r < k; ++r) {
        const uint32_t mi = basis.metadata[r].modulus;
        meta.modulus[r] = static_cast<uint8_t>(mi);
        meta.barrett_mu[r] = basis.metadata[r].barrett_mu;
        meta.centered_offset[r] = basis.centered_offsets[r];
        for (int byte = 0; byte < 4; ++byte) {
          meta.prefix_bytes[r][byte] =
              static_cast<uint8_t>(basis.prefix_mod_p[r] >> (8 * byte));
        }
        uint32_t prefix = 1u % mi;  // (m_0..m_{j-1}) mod m_i
        for (size_t j = 0; j < r; ++j) {
          meta.garner_w[r][j] = static_cast<uint8_t>(prefix);
          prefix = prefix * basis.metadata[j].modulus % mi;
        }
        meta.garner_inv[r] = static_cast<uint8_t>(r == 0 ? 1u : inverse(prefix, mi));
      }
      std::memcpy(meta_bytes.data(), &meta, sizeof(meta));
    } else {
      std::memcpy(meta_bytes.data(), impl_->rns_basis.metadata.data(),
                  impl_->rns_basis.metadata.size() * sizeof(rns_modulus_info_t));
    }
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                static_cast<uint32_t>(meta_offset),
                                meta_bytes.data(),
                                impl_->bytes_meta_per_dpu, DPU_XFER_DEFAULT));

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
  const size_t elems_C = impl_->elems_C_per_dpu;
  impl_->profiler.Reset();
  impl_->last_answer_timing = {};

  // Pack single-DPU query buffer B.
  {
    Profiler::ScopedTimer timer(impl_->profiler, kPackQueryStage);
    if (impl_->is_rns) {
      std::fill(impl_->packed_B_rns.begin(), impl_->packed_B_rns.end(), 0u);
      const size_t nr_planes = impl_->rns_basis.metadata.size();
      const size_t total_plane_blocks = nr_planes * static_cast<size_t>(s);
      const size_t bl = impl_->blocks_per_dpu;   // s in the row layout
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (size_t plane_block = 0; plane_block < total_plane_blocks;
           ++plane_block) {
        const size_t plane = plane_block / static_cast<size_t>(s);
        const uint32_t blk =
            static_cast<uint32_t>(plane_block - plane * static_cast<size_t>(s));
        const uint8_t mod = impl_->rns_basis.metadata[plane].modulus;
        // Group g's slice is [plane][Bl][n_pad] at g * bytes_B_per_dpu.
        const size_t g = blk / bl, lb = blk % bl;
        uint8_t *dst = impl_->packed_B_rns.data() + g * impl_->bytes_B_per_dpu +
                       ((plane * bl + lb) * n_size_pad);
        const uint32_t *src = query_vec + static_cast<size_t>(blk) * b;
        for (uint32_t j = 0; j < b; ++j) {
          dst[j] = CenteredResidue(src[j], impl_->p_mod, mod);
        }
      }
    } else {
      uint32_t *packed_B = impl_->packed_B.data();
      if (n_size_pad == b) {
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
    if (impl_->split_blocks) {
      // Each DPU gets its group's Bl query blocks (packed_B is [G][Bl][n_pad]).
      uint32_t qi = 0;
      struct dpu_set_t qd;
      const size_t slice = static_cast<size_t>(impl_->blocks_per_dpu) * n_size_pad;
      DPU_FOREACH(impl_->dpu_set, qd, qi) {
        const size_t g = std::min(
            static_cast<size_t>(impl_->dpu_blk_start[qi] / impl_->blocks_per_dpu),
            static_cast<size_t>(impl_->block_groups - 1));
        DPU_ASSERT(dpu_prepare_xfer(
            qd, impl_->is_rns
                    ? static_cast<void *>(impl_->packed_B_rns.data() +
                                          g * impl_->bytes_B_per_dpu)
                    : static_cast<void *>(impl_->packed_B.data() + g * slice)));
      }
      DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU,
                               DPU_MRAM_HEAP_POINTER_NAME, query_base_offset,
                               impl_->bytes_B_per_dpu, DPU_XFER_DEFAULT));
    } else {
      DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                  query_base_offset,
                                  impl_->is_rns
                                      ? static_cast<const void *>(
                                            impl_->packed_B_rns.data())
                                      : static_cast<const void *>(
                                            impl_->packed_B.data()),
                                  impl_->bytes_B_per_dpu,
                                  DPU_XFER_DEFAULT));
    }
  }

  // Launch DPU kernel
  {
    Profiler::ScopedTimer timer(impl_->profiler, kKernelStage);
    DPU_ASSERT(dpu_launch(impl_->dpu_set, DPU_SYNCHRONOUS));
  }

  // Read results from MRAM (after A + B) into reused buffer.
  uint32_t i = 0;
  struct dpu_set_t dpu;
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HPrepareStage);
    if (impl_->is_rns && !impl_->rns_dpu_crt) {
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

  if (impl_->is_u16) {
    // Matrix values 65536 were stored as 0: add their contribution
    // 65536 * q = -q (mod p) to the affected outputs.
    Profiler::ScopedTimer timer(impl_->profiler, kResultReconstructStage);
    const uint32_t p = impl_->p_mod;
    uint32_t *C = impl_->packed_C.data();
    for (size_t e = 0; e < impl_->u16_fix_c.size(); ++e) {
      const uint32_t q = query_vec[impl_->u16_fix_q[e]] % p;
      uint32_t &out = C[impl_->u16_fix_c[e]];
      out = out >= q ? out - q : out + p - q;
    }
  }

  if (impl_->is_rns && !impl_->rns_dpu_crt) {
    {
      Profiler::ScopedTimer timer(impl_->profiler, kResultReconstructStage);
      if (packed_result_layout) {
        std::fill(impl_->packed_C.begin(), impl_->packed_C.end(), 0u);
      }
      // Per DPU: C is [plane][Bl][max_rows] residues; lb is the local block.
      const uint32_t bl = impl_->blocks_per_dpu;
      const size_t total_dpu_blocks = static_cast<size_t>(impl_->nr_dpus) * bl;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (size_t dpu_block = 0; dpu_block < total_dpu_blocks; ++dpu_block) {
        const uint32_t d = static_cast<uint32_t>(dpu_block / bl);
        const uint32_t lb = static_cast<uint32_t>(dpu_block - static_cast<size_t>(d) * bl);
        const uint32_t global_row_start = impl_->dpu_row_start[d];
        const uint32_t local_rows = impl_->dpu_rows[d];
        if (local_rows == 0u || lb >= impl_->dpu_blks[d]) {
          continue;
        }
        const uint32_t blk = impl_->dpu_blk_start[d] + lb;
        const uint8_t *src_blk =
            impl_->packed_C_rns.data() +
            static_cast<size_t>(d) * impl_->bytes_C_per_dpu +
            static_cast<size_t>(lb) * impl_->max_rows;
        const size_t plane_stride = static_cast<size_t>(bl) * impl_->max_rows;
        const auto &basis = impl_->rns_basis;
        if (basis.centered) {
          // Shift the centered sum into [0, 2B]: add B mod m_i to residue i.
          uint8_t *res = impl_->packed_C_rns.data() +
                         static_cast<size_t>(d) * impl_->bytes_C_per_dpu +
                         static_cast<size_t>(lb) * impl_->max_rows;
          for (size_t i = 0; i < basis.metadata.size(); ++i) {
            const uint32_t mod = basis.metadata[i].modulus;
            const uint32_t off = basis.centered_offsets[i];
            uint8_t *r = res + i * plane_stride;
            for (uint32_t lr = 0; lr < local_rows; ++lr) {
              const uint32_t v = r[lr] + off;
              r[lr] = static_cast<uint8_t>(v >= mod ? v - mod : v);
            }
          }
        }
        uint32_t *dst_blk = packed_result_layout
                                ? impl_->packed_C.data() +
                                      static_cast<size_t>(d) *
                                          impl_->elems_C_per_dpu +
                                      static_cast<size_t>(lb) *
                                          impl_->max_rows
                                : impl_->unpack_buffer.data() +
                                      static_cast<size_t>(blk) * m +
                                      global_row_start;

#if defined(__AVX2__)
        ReconstructRnsBlockAvx2(
            dst_blk, src_blk, local_rows,
            static_cast<uint32_t>(bl * impl_->max_rows),
            impl_->rns_basis, impl_->p_mod);
#else
        for (uint32_t lr = 0; lr < local_rows; ++lr) {
          const uint8_t *residues = src_blk + lr;
          dst_blk[lr] = ReconstructRnsValue(
              residues,
              static_cast<uint32_t>(bl * impl_->max_rows),
              impl_->rns_basis, impl_->p_mod);
        }
#endif
        if (basis.centered && basis.centered_offset_mod_p != 0u) {
          // Reconstruction gave (sum + B) mod p: remove B.
          const uint32_t p = impl_->p_mod;
          const uint32_t off = basis.centered_offset_mod_p;
          for (uint32_t lr = 0; lr < local_rows; ++lr) {
            const uint32_t v = dst_blk[lr];
            dst_blk[lr] = v >= off ? v - off : v + p - off;
          }
        }
      }
    }
  }
}

std::vector<uint32_t>
PimContext::AnswerPacked(const uint32_t *query_vec) const {
  Timer total_timer;
  RunAnswerImpl(query_vec, true);
  impl_->last_answer_timing.total_ns = total_timer.ElapsedNs();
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
  if (impl_->is_batch) {
    return AnswerBatchView(query_vec, 1u);   // the batch kernel's layout
  }
  Timer total_timer;
  const uint32_t s = impl_->s_blocks;
  const uint32_t m = impl_->m_rows;
  const size_t elems_C = impl_->elems_C_per_dpu;
  RunAnswerImpl(query_vec, false);

  // Unpack results into [s][m] layout matching BlockMatVecProduct output
  uint32_t *result = impl_->unpack_buffer.data();

  // Copy contiguous slices per (block, dpu). This is much faster than
  // row-by-row scatter and lets libc memcpy use SIMD internally.
  if (!impl_->is_rns || impl_->rns_dpu_crt) {
    Profiler::ScopedTimer timer(impl_->profiler, kUnpackStage);
    if (impl_->split_blocks) {
      // Each (block, row range) comes from exactly one DPU.
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 8)
#endif
      for (uint32_t d = 0; d < impl_->nr_dpus; ++d) {
        const uint32_t global_row_start = impl_->dpu_row_start[d];
        const uint32_t local_rows = impl_->dpu_rows[d];
        for (uint32_t lb = 0; local_rows > 0u && lb < impl_->dpu_blks[d]; ++lb) {
          const uint32_t blk = impl_->dpu_blk_start[d] + lb;
          const uint32_t *src = impl_->packed_C.data() +
                                static_cast<size_t>(d) * elems_C +
                                static_cast<size_t>(lb) * impl_->max_rows;
          std::memcpy(result + static_cast<size_t>(blk) * m + global_row_start, src,
                      static_cast<size_t>(local_rows) * sizeof(uint32_t));
        }
      }
    } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
      uint32_t *dst_blk = result + static_cast<size_t>(blk) * m;
      for (uint32_t d = 0; d < impl_->nr_dpus; ++d) {
        const uint32_t global_row_start = impl_->dpu_row_start[d];
        const uint32_t local_rows = impl_->dpu_rows[d];
        if (local_rows == 0u) {
          continue;
        }
        const uint32_t *src = impl_->packed_C.data() +
                              static_cast<size_t>(d) * elems_C +
                              static_cast<size_t>(blk) * impl_->max_rows;
        std::memcpy(dst_blk + global_row_start, src,
                    static_cast<size_t>(local_rows) * sizeof(uint32_t));
      }
    }
    }
  }
  impl_->last_answer_timing.total_ns = total_timer.ElapsedNs();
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


const std::vector<uint32_t>& PimContext::AnswerBatchView(const uint32_t *queries,
                                                         uint32_t nq) const {
  if (!impl_->matrix_loaded) {
    throw std::runtime_error("PimContext: matrix not loaded");
  }
  const uint32_t s = impl_->s_blocks;
  const uint32_t b = impl_->b_cols;
  const uint32_t m = impl_->m_rows;
  const size_t qlen = static_cast<size_t>(s) * b;
  const size_t rlen = static_cast<size_t>(s) * m;
  if (!impl_->is_batch) {   // one Answer per query
    impl_->batch_out.resize(static_cast<size_t>(nq) * rlen);
    for (uint32_t q = 0; q < nq; ++q) {
      const auto &r = AnswerView(queries + q * qlen);
      std::copy(r.begin(), r.end(), impl_->batch_out.begin() + q * rlen);
    }
    return impl_->batch_out;
  }
  if (nq == 0u || nq > kMaxBatch) {
    throw std::runtime_error("AnswerBatchView: 1 to 8 queries per batch");
  }
  Timer total_timer;
  impl_->profiler.Reset();
  impl_->last_answer_timing = {};

  const uint32_t pairs = (nq + 1u) / 2u;
  const uint32_t n_pad = impl_->n_size_pad;
  const uint32_t bl = impl_->blocks_per_dpu;   // s in the row layout
  const uint32_t groups = impl_->block_groups;
  const size_t elems_C = impl_->elems_C_per_dpu;
  // Per group: [pair][Bl][n_pad][2] (the kernel's B layout); an odd batch's
  // last pair has a zero second query.
  const size_t pair_elems = static_cast<size_t>(bl) * n_pad * 2u;
  const size_t group_elems = static_cast<size_t>(pairs) * pair_elems;
  {
    Profiler::ScopedTimer timer(impl_->profiler, kPackQueryStage);
    impl_->packed_B_batch.assign(static_cast<size_t>(groups) * group_elems, 0u);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t blk = 0; blk < s; ++blk) {
      const size_t g = blk / bl, lb = blk % bl;
      for (uint32_t k = 0; k < pairs; ++k) {
        uint32_t *dst = impl_->packed_B_batch.data() + g * group_elems + k * pair_elems +
                        lb * n_pad * 2u;
        const uint32_t *q0 = queries + (2u * k) * qlen + static_cast<size_t>(blk) * b;
        const uint32_t *q1 = 2u * k + 1u < nq
                                 ? queries + (2u * k + 1u) * qlen + static_cast<size_t>(blk) * b
                                 : nullptr;
        for (uint32_t j = 0; j < b; ++j) {
          dst[2u * j] = q0[j];
          dst[2u * j + 1u] = q1 ? q1[j] : 0u;
        }
      }
    }
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kH2DQueryStage);
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, "BATCH_SIZE", 0, &nq, sizeof(nq),
                                DPU_XFER_DEFAULT));
    const uint32_t offset = static_cast<uint32_t>(impl_->bytes_A_per_dpu);
    const size_t bytes = group_elems * sizeof(uint32_t);
    if (impl_->split_blocks) {
      uint32_t qi = 0;
      struct dpu_set_t qd;
      DPU_FOREACH(impl_->dpu_set, qd, qi) {
        const size_t g = std::min(
            static_cast<size_t>(impl_->dpu_blk_start[qi] / bl),
            static_cast<size_t>(groups - 1u));
        DPU_ASSERT(dpu_prepare_xfer(qd, impl_->packed_B_batch.data() + g * group_elems));
      }
      DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME,
                               offset, bytes, DPU_XFER_DEFAULT));
    } else {
      DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME, offset,
                                  impl_->packed_B_batch.data(), bytes, DPU_XFER_DEFAULT));
    }
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kKernelStage);
    DPU_ASSERT(dpu_launch(impl_->dpu_set, DPU_SYNCHRONOUS));
  }
  // C per DPU: [nq][Bl][max_rows], after A and the query pairs.
  const size_t c_elems = static_cast<size_t>(nq) * elems_C;
  impl_->packed_C_batch.resize(static_cast<size_t>(impl_->nr_dpus) * c_elems);
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HPrepareStage);
    uint32_t i = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(impl_->dpu_set, dpu, i) {
      DPU_ASSERT(dpu_prepare_xfer(dpu, impl_->packed_C_batch.data() + i * c_elems));
    }
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HResultStage);
    const size_t offset = impl_->bytes_A_per_dpu + group_elems * sizeof(uint32_t);
    DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME,
                             offset, c_elems * sizeof(uint32_t), DPU_XFER_DEFAULT));
  }
  {
    // Matrix values 65536 were stored as 0: add 65536 * q = -q per query.
    Profiler::ScopedTimer timer(impl_->profiler, kResultReconstructStage);
    const uint32_t p = impl_->p_mod;
    uint32_t *C = impl_->packed_C_batch.data();
    for (size_t e = 0; e < impl_->u16_fix_c.size(); ++e) {
      const size_t d = impl_->u16_fix_c[e] / elems_C;
      const size_t rem = impl_->u16_fix_c[e] % elems_C;
      for (uint32_t q = 0; q < nq; ++q) {
        const uint32_t v = queries[q * qlen + impl_->u16_fix_q[e]] % p;
        uint32_t &out = C[(d * nq + q) * elems_C + rem];
        out = out >= v ? out - v : out + p - v;
      }
    }
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kUnpackStage);
    impl_->batch_out.resize(static_cast<size_t>(nq) * rlen);
    uint32_t *out = impl_->batch_out.data();
    const uint32_t *C = impl_->packed_C_batch.data();
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 8)
#endif
    for (uint32_t d = 0; d < impl_->nr_dpus; ++d) {
      const uint32_t row_start = impl_->dpu_row_start[d];
      const uint32_t rows = impl_->dpu_rows[d];
      for (uint32_t lb = 0; rows > 0u && lb < impl_->dpu_blks[d]; ++lb) {
        const uint32_t blk = impl_->dpu_blk_start[d] + lb;
        for (uint32_t q = 0; q < nq; ++q) {
          std::memcpy(out + q * rlen + static_cast<size_t>(blk) * m + row_start,
                      C + (static_cast<size_t>(d) * nq + q) * elems_C +
                          static_cast<size_t>(lb) * impl_->max_rows,
                      static_cast<size_t>(rows) * sizeof(uint32_t));
        }
      }
    }
  }
  auto &t = impl_->last_answer_timing;
  t.total_ns = total_timer.ElapsedNs();
  t.pack_query_ns = impl_->profiler.Get(kPackQueryStage);
  t.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  t.kernel_ns = impl_->profiler.Get(kKernelStage);
  t.d2h_prepare_ns = impl_->profiler.Get(kD2HPrepareStage);
  t.d2h_result_ns = impl_->profiler.Get(kD2HResultStage);
  t.result_reconstruct_ns = impl_->profiler.Get(kResultReconstructStage);
  t.unpack_result_ns = impl_->profiler.Get(kUnpackStage);
  return impl_->batch_out;
}

std::vector<uint32_t> PimContext::Answer(const uint32_t *query_vec) const {
  return AnswerView(query_vec);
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
void PimContext::LoadMatrix(const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t) {}

const std::vector<uint32_t>& PimContext::AnswerView(const uint32_t *) const {
  static const std::vector<uint32_t> empty;
  return empty;
}

std::vector<uint32_t> PimContext::Answer(const uint32_t *query_vec) const {
  return AnswerView(query_vec);
}

const std::vector<uint32_t>& PimContext::AnswerBatchView(const uint32_t *, uint32_t) const {
  static const std::vector<uint32_t> empty;
  return empty;
}

std::vector<uint32_t> PimContext::AnswerPacked(const uint32_t *) const {
  return {};
}

PimAnswerTiming PimContext::LastAnswerTiming() const { return {}; }
std::vector<uint32_t> PimContext::RnsModuli() const { return {}; }

uint32_t PimContext::NumDpus() const { return 0; }
bool PimContext::IsLoaded() const { return false; }

} // namespace emvp

#endif
