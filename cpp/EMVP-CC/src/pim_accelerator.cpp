#include "emvp_cc/pim_accelerator.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "common.h"
#include "emvp_cc/profiler.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef ENABLE_PIM

extern "C" {
#include <dpu.h>
}

namespace emvpcc {

static uint32_t ceil_div(uint32_t num, uint32_t den) {
  return (num + den - 1u) / den;
}

static uint32_t round_up_multiple(uint32_t v, uint32_t mul) {
  return ((v + mul - 1u) / mul) * mul;
}

enum PimProfileStage : size_t {
  kPackQueryStage = 0,
  kH2DQueryStage = 1,
  kKernelStage = 2,
  kD2HResultStage = 3,
  kUnpackStage = 4,
  kPimProfileStageCount = 5,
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

  // Reused per-query host scratch buffers (avoid repeated allocations).
  mutable std::vector<uint32_t> packed_B;
  mutable std::vector<uint32_t> packed_C;
  mutable std::vector<uint32_t> unpack_buffer;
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
  const char *binary = dpu_binary ? dpu_binary : "./dpu_gemv";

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

  const uint32_t align_elems = 8u / sizeof(uint32_t); // 2
  const uint32_t n_size_pad = round_up_multiple(b, align_elems);

  const uint32_t rows_per_dpu = ceil_div(m, impl_->nr_dpus);
  const uint32_t max_rows = std::max(align_elems, round_up_multiple(rows_per_dpu, align_elems));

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
  impl_->bytes_A_per_dpu = elems_A * sizeof(uint32_t);
  impl_->bytes_B_per_dpu = elems_B * sizeof(uint32_t);
  impl_->bytes_C_per_dpu = elems_C * sizeof(uint32_t);

  // Check MRAM capacity (62 MiB soft limit per DPU)
  const size_t bytes_per_dpu = impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu + impl_->bytes_C_per_dpu;
  const size_t mram_limit = static_cast<size_t>(62) * 1024 * 1024;
  if (bytes_per_dpu > mram_limit) {
    throw std::runtime_error(
        "PimContext: per-DPU data (" + std::to_string(bytes_per_dpu) +
        " bytes) exceeds MRAM limit (" + std::to_string(mram_limit) +
        " bytes). Use more DPUs or smaller params.");
  }

  // Pack per-DPU arguments
  std::vector<dpu_arguments_t> input_args(impl_->nr_dpus);
  std::vector<uint32_t> packed_A(static_cast<size_t>(impl_->nr_dpus) * elems_A,
                                 0);

  // Pack A in parallel across DPUs. Each iteration writes disjoint regions
  // in both input_args and packed_A.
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

    uint32_t *A_d = packed_A.data() + static_cast<size_t>(d) * elems_A;

    // Pack from block-row-major encoded matrix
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

  // Transfer arguments
  uint32_t i = 0;
  struct dpu_set_t dpu;
  DPU_FOREACH(impl_->dpu_set, dpu, i) {
    DPU_ASSERT(dpu_prepare_xfer(dpu, &input_args[i]));
  }
  DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU, "DPU_INPUT_ARGUMENTS", 0, sizeof(dpu_arguments_t), DPU_XFER_DEFAULT));

  // Transfer matrix A to MRAM base
  i = 0;
  DPU_FOREACH(impl_->dpu_set, dpu, i) {
    DPU_ASSERT(dpu_prepare_xfer(dpu, packed_A.data() + static_cast<size_t>(i) * elems_A));
  }
  DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_TO_DPU, DPU_MRAM_HEAP_POINTER_NAME, 0, impl_->bytes_A_per_dpu, DPU_XFER_DEFAULT));

  impl_->packed_B.assign(elems_B, 0);
  impl_->packed_C.assign(static_cast<size_t>(impl_->nr_dpus) * elems_C, 0);
  impl_->unpack_buffer.assign(static_cast<size_t>(s) * m, 0);

  impl_->matrix_loaded = true;
}

void PimContext::RunAnswerPacked(const uint32_t *query_vec) const {
  if (!impl_->matrix_loaded) {
    throw std::runtime_error("PimContext: matrix not loaded");
  }

  const uint32_t s = impl_->s_blocks;
  const uint32_t b = impl_->b_cols;
  const uint32_t n_size_pad = impl_->n_size_pad;
  const size_t elems_C = impl_->elems_C_per_dpu;
  impl_->profiler.Reset();
  impl_->last_answer_timing = {};

  // Pack single-DPU query buffer B.
  {
    Profiler::ScopedTimer timer(impl_->profiler, kPackQueryStage);
    uint32_t *packed_B = impl_->packed_B.data();
    for (uint32_t blk = 0; blk < s; ++blk) {
      CopyU32Vectorized(packed_B + static_cast<size_t>(blk) * n_size_pad,
                        query_vec + static_cast<size_t>(blk) * b, b);
    }
  }

  // Broadcast B once to all DPUs (after matrix A).
  {
    Profiler::ScopedTimer timer(impl_->profiler, kH2DQueryStage);
    DPU_ASSERT(dpu_broadcast_to(impl_->dpu_set, DPU_MRAM_HEAP_POINTER_NAME,
                                static_cast<uint32_t>(impl_->bytes_A_per_dpu),
                                impl_->packed_B.data(), impl_->bytes_B_per_dpu,
                                DPU_XFER_DEFAULT));
  }

  // Launch DPU kernel
  {
    Profiler::ScopedTimer timer(impl_->profiler, kKernelStage);
    DPU_ASSERT(dpu_launch(impl_->dpu_set, DPU_SYNCHRONOUS));
  }

  // Read results from MRAM (after A + B) into reused buffer.
  uint32_t i = 0;
  struct dpu_set_t dpu;
  DPU_FOREACH(impl_->dpu_set, dpu, i) {
    DPU_ASSERT(dpu_prepare_xfer(dpu, impl_->packed_C.data() +
                                         static_cast<size_t>(i) * elems_C));
  }
  {
    Profiler::ScopedTimer timer(impl_->profiler, kD2HResultStage);
    DPU_ASSERT(dpu_push_xfer(impl_->dpu_set, DPU_XFER_FROM_DPU,
                             DPU_MRAM_HEAP_POINTER_NAME,
                             impl_->bytes_A_per_dpu + impl_->bytes_B_per_dpu,
                             impl_->bytes_C_per_dpu, DPU_XFER_DEFAULT));
  }

  impl_->last_answer_timing.pack_query_ns =
      impl_->profiler.Get(kPackQueryStage);
  impl_->last_answer_timing.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  impl_->last_answer_timing.kernel_ns = impl_->profiler.Get(kKernelStage);
  impl_->last_answer_timing.d2h_result_ns =
      impl_->profiler.Get(kD2HResultStage);
  impl_->last_answer_timing.unpack_result_ns =
      impl_->profiler.Get(kUnpackStage);
}

std::vector<uint32_t>
PimContext::AnswerPacked(const uint32_t *query_vec) const {
  RunAnswerPacked(query_vec);
  return impl_->packed_C;
}

std::vector<uint32_t> PimContext::Answer(const uint32_t *query_vec) const {
  const uint32_t s = impl_->s_blocks;
  const uint32_t m = impl_->m_rows;
  const size_t elems_C = impl_->elems_C_per_dpu;
  RunAnswerPacked(query_vec);

  // Unpack results into [s][m] layout matching BlockMatVecProduct output
  uint32_t *result = impl_->unpack_buffer.data();

  // Copy contiguous slices per (block, dpu). This is much faster than
  // row-by-row scatter and lets libc memcpy use SIMD internally.
  {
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
        const uint32_t local_rows = std::min(impl_->rows_per_dpu, m - global_row_start);
        const uint32_t *src = impl_->packed_C.data() + static_cast<size_t>(d) * elems_C + static_cast<size_t>(blk) * impl_->max_rows;
        std::memcpy(dst_blk + global_row_start, src, static_cast<size_t>(local_rows) * sizeof(uint32_t));
      }
    }
  }
  impl_->last_answer_timing.pack_query_ns = impl_->profiler.Get(kPackQueryStage);
  impl_->last_answer_timing.h2d_query_ns = impl_->profiler.Get(kH2DQueryStage);
  impl_->last_answer_timing.kernel_ns = impl_->profiler.Get(kKernelStage);
  impl_->last_answer_timing.d2h_result_ns = impl_->profiler.Get(kD2HResultStage);
  impl_->last_answer_timing.unpack_result_ns = impl_->profiler.Get(kUnpackStage);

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

} // namespace emvpcc

#else // !ENABLE_PIM

namespace emvpcc {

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

} // namespace emvpcc

#endif
