// Standalone benchmark for the experimental multi-query Fermat DPU kernel.
// It does not alter the search server or the production PimContext path.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <elf.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {
#include <dpu.h>
#include <dpu_management.h>
}

#include "dpu/common.h"
#include "pim_accelerator.h"
#include "slsn_mvp.h"
#include "utils.h"

#ifndef DPU_BINARY_DIR
#define DPU_BINARY_DIR "."
#endif

namespace {

using Clock = std::chrono::steady_clock;

constexpr double kSecurityBits = 128.0;
constexpr double kExpansionFactor = 1.25;
constexpr uint32_t kPrime = 65537;
constexpr int64_t kSeed = 1;
constexpr uint32_t kMaxBatchSize = 16;

uint32_t ParseU32(const std::string& text) {
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    throw std::invalid_argument("expected an unsigned integer: " + text);
  const auto value = std::stoull(text);
  if (value > UINT32_MAX)
    throw std::invalid_argument("integer exceeds uint32 range: " + text);
  return static_cast<uint32_t>(value);
}

// Read only the executable segment: unused IRAM may retain an older program
// and must not be reported as an instruction-memory mismatch.
uint32_t CodeBytes(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  Elf32_Ehdr header{};
  file.read(reinterpret_cast<char*>(&header), sizeof(header));
  if (!file || std::memcmp(header.e_ident, ELFMAG, SELFMAG) ||
      header.e_ident[EI_CLASS] != ELFCLASS32 ||
      header.e_ident[EI_DATA] != ELFDATA2LSB ||
      header.e_phentsize != sizeof(Elf32_Phdr))
    throw std::runtime_error("expected a little-endian ELF32 DPU binary: " + path);
  for (uint32_t i = 0; i < header.e_phnum; ++i) {
    Elf32_Phdr segment{};
    file.seekg(uint64_t(header.e_phoff) + i * sizeof(segment));
    file.read(reinterpret_cast<char*>(&segment), sizeof(segment));
    if (!file) break;
    if (segment.p_type == PT_LOAD && segment.p_vaddr == 0x80000000u &&
        (segment.p_flags & PF_X) && segment.p_filesz &&
        segment.p_filesz <= 31744 && segment.p_filesz % 8 == 0)
      return segment.p_filesz;
  }
  throw std::runtime_error("missing executable IRAM segment: " + path);
}

struct Options {
  std::vector<uint32_t> batch_sizes{1, 2, 4, 8, 16};
  uint32_t db_gib = 1;
  uint32_t l_cols = 1u << 14;
  uint32_t nr_dpus = 0;
  uint32_t rows = 0;
  uint32_t blocks = 3;
  uint32_t block_cols = 1024;
  bool cpu_check = false;
  bool edge_values = false;
  bool memory_check = false;
  int64_t replicate_row = -1;
  int repetitions = 3;
  std::string kernel = "original";
  std::string baseline_binary =
      std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat.bin";
  std::string batch_binary;
  std::string output;
};

std::vector<uint32_t> ParseBatchSizes(const std::string& value) {
  std::vector<uint32_t> result;
  std::stringstream stream(value);
  std::string token;
  while (std::getline(stream, token, ',')) {
    const uint32_t batch = ParseU32(token);
    if (batch == 0 || batch > kMaxBatchSize) {
      throw std::invalid_argument("batch sizes must be between 1 and 16");
    }
    result.push_back(batch);
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  if (result.empty()) {
    throw std::invalid_argument("batch size list must not be empty");
  }
  return result;
}

void PrintUsage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n"
      << "  --batch-sizes 1,2,4,8,16\n"
      << "  --repetitions N\n"
      << "  --db-gib N\n"
      << "  --l-cols N\n"
      << "  --dpus N              0 means all available DPUs\n"
      << "  --rows N --blocks N --block-cols N   Override derived shape\n"
      << "  --cpu-check           Check every baseline result against uint64 CPU arithmetic\n"
      << "  --edge-values         Inject 0, 1, 65535, 65536 into matrix and queries\n"
      << "  --memory-check        Test experimental scratch WRAM before timing\n"
      << "  --replicate-row N     Diagnostic: repeat row N in every block\n"
      << "  --baseline-binary PATH\n"
      << "  --kernel original|qps Default: original\n"
      << "  --batch-binary PATH   Overrides --kernel regardless of option order\n"
      << "  --out PATH\n";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(arg + " requires a value");
      }
      return argv[++i];
    };

    if (arg == "--batch-sizes") {
      options.batch_sizes = ParseBatchSizes(require_value());
    } else if (arg == "--repetitions") {
      options.repetitions = std::stoi(require_value());
    } else if (arg == "--db-gib") {
      options.db_gib = ParseU32(require_value());
    } else if (arg == "--l-cols") {
      options.l_cols = ParseU32(require_value());
    } else if (arg == "--dpus") {
      options.nr_dpus = ParseU32(require_value());
    } else if (arg == "--rows") {
      options.rows = ParseU32(require_value());
      if (!options.rows) throw std::invalid_argument("rows must be positive");
    } else if (arg == "--blocks") {
      options.blocks = ParseU32(require_value());
    } else if (arg == "--block-cols") {
      options.block_cols = ParseU32(require_value());
    } else if (arg == "--cpu-check") {
      options.cpu_check = true;
    } else if (arg == "--edge-values") {
      options.edge_values = true;
    } else if (arg == "--memory-check") {
      options.memory_check = true;
    } else if (arg == "--replicate-row") {
      options.replicate_row = ParseU32(require_value());
    } else if (arg == "--baseline-binary") {
      options.baseline_binary = require_value();
    } else if (arg == "--kernel") {
      options.kernel = require_value();
      if (options.kernel != "original" && options.kernel != "qps")
        throw std::invalid_argument("kernel must be original or qps");
    } else if (arg == "--batch-binary") {
      options.batch_binary = require_value();
      if (options.batch_binary.empty())
        throw std::invalid_argument("batch-binary must not be empty");
    } else if (arg == "--out") {
      options.output = require_value();
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown argument: " + arg);
    }
  }

  if (options.repetitions <= 0 || options.db_gib == 0 ||
      options.l_cols == 0 || options.blocks == 0 || options.block_cols == 0 ||
      options.block_cols > 65536 || options.blocks > 65536) {
    throw std::invalid_argument(
        "repetitions, db-gib, and l-cols must be positive; blocks and block-cols must be in 1..65536");
  }
  if (options.batch_binary.empty()) {
    options.batch_binary = std::string(DPU_BINARY_DIR) +
        (options.kernel == "qps" ? "/dpu_gemv_fermat_batch_qps.bin"
                                 : "/dpu_gemv_fermat_batch.bin");
  }
  return options;
}

uint32_t CeilDiv(uint32_t value, uint32_t divisor) {
  return (value + divisor - 1u) / divisor;
}

uint32_t RoundUp(uint32_t value, uint32_t multiple) {
  return CeilDiv(value, multiple) * multiple;
}

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

struct Timing {
  double total_ms = 0.0;
  double pack_ms = 0.0;
  double h2d_ms = 0.0;
  double kernel_ms = 0.0;
  double d2h_ms = 0.0;
};

Timing operator+(const Timing& lhs, const Timing& rhs) {
  return Timing{lhs.total_ms + rhs.total_ms,
                lhs.pack_ms + rhs.pack_ms,
                lhs.h2d_ms + rhs.h2d_ms,
                lhs.kernel_ms + rhs.kernel_ms,
                lhs.d2h_ms + rhs.d2h_ms};
}

Timing FromPimTiming(const emvp::PimAnswerTiming& timing) {
  constexpr double kNsToMs = 1.0e-6;
  return Timing{
      timing.total_ns * kNsToMs,
      timing.pack_query_ns * kNsToMs,
      timing.h2d_query_ns * kNsToMs,
      timing.kernel_ns * kNsToMs,
      (timing.d2h_prepare_ns + timing.d2h_result_ns) * kNsToMs};
}

class FermatBatchContext {
 public:
  FermatBatchContext(uint32_t requested_dpus, const std::string& binary) {
    code_bytes_ = CodeBytes(binary);
    DPU_ASSERT(dpu_alloc(requested_dpus == 0 ? DPU_ALLOCATE_ALL
                                             : requested_dpus,
                         nullptr, &dpu_set_));
    allocated_ = true;
    DPU_ASSERT(dpu_load(dpu_set_, binary.c_str(), &program_));
    DPU_ASSERT(dpu_get_nr_dpus(dpu_set_, &nr_dpus_));
  }

  ~FermatBatchContext() {
    if (allocated_) {
      dpu_free(dpu_set_);
    }
  }

  FermatBatchContext(const FermatBatchContext&) = delete;
  FermatBatchContext& operator=(const FermatBatchContext&) = delete;

  void LoadMatrix(const emvp::Matrix& matrix, uint32_t blocks) {
    if (matrix.cols % blocks != 0u) {
      throw std::runtime_error("matrix columns are not divisible by blocks");
    }

    m_rows_ = matrix.rows;
    n_cols_ = matrix.cols;
    blocks_ = blocks;
    block_cols_ = n_cols_ / blocks_;
    n_size_pad_ = RoundUp(block_cols_, 2u);
    rows_per_dpu_ = CeilDiv(m_rows_, nr_dpus_);
    max_rows_ = std::max(2u, RoundUp(rows_per_dpu_, 2u));

    elems_A_ = static_cast<size_t>(blocks_) * max_rows_ * n_size_pad_;
    elems_B_ = static_cast<size_t>(blocks_) * n_size_pad_;
    elems_C_ = static_cast<size_t>(blocks_) * max_rows_;

    bytes_A_ = elems_A_ * sizeof(uint32_t);
    bytes_B_ = elems_B_ * sizeof(uint32_t);
    bytes_C_ = elems_C_ * sizeof(uint32_t);

    const size_t maximum_bytes =
        bytes_A_ + kMaxBatchSize * (bytes_B_ + bytes_C_);
    const size_t mram_limit = static_cast<size_t>(62) * 1024 * 1024;
    if (maximum_bytes > mram_limit) {
      throw std::runtime_error(
          "maximum batch layout needs " + std::to_string(maximum_bytes) +
          " bytes per DPU, exceeding the 62 MiB soft limit");
    }

    std::vector<uint32_t> packed_A(
        static_cast<size_t>(nr_dpus_) * elems_A_, 0u);

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t d = 0; d < nr_dpus_; ++d) {
      const uint32_t global_row_start = d * rows_per_dpu_;
      const uint32_t local_rows =
          global_row_start < m_rows_
              ? std::min(rows_per_dpu_, m_rows_ - global_row_start)
              : 0u;
      uint32_t* destination =
          packed_A.data() + static_cast<size_t>(d) * elems_A_;

      for (uint32_t block = 0; block < blocks_; ++block) {
        for (uint32_t local_row = 0; local_row < local_rows; ++local_row) {
          const uint32_t global_row = global_row_start + local_row;
          const uint32_t* source =
              matrix.data.data() +
              static_cast<size_t>(block) * m_rows_ * block_cols_ +
              static_cast<size_t>(global_row) * block_cols_;
          uint32_t* target =
              destination +
              static_cast<size_t>(block) * max_rows_ * n_size_pad_ +
              static_cast<size_t>(local_row) * n_size_pad_;
          std::memcpy(target, source,
                      static_cast<size_t>(block_cols_) * sizeof(uint32_t));
        }
      }
    }

    uint32_t index = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(dpu_set_, dpu, index) {
      DPU_ASSERT(dpu_prepare_xfer(
          dpu, packed_A.data() + static_cast<size_t>(index) * elems_A_));
    }
    DPU_ASSERT(dpu_push_xfer(dpu_set_, DPU_XFER_TO_DPU,
                             DPU_MRAM_HEAP_POINTER_NAME, 0, bytes_A_,
                             DPU_XFER_DEFAULT));

    packed_B_.assign(kMaxBatchSize * elems_B_, 0u);
    packed_C_.assign(static_cast<size_t>(nr_dpus_) * kMaxBatchSize *
                         elems_C_,
                     0u);
    loaded_ = true;
  }

  void ConfigureBatchSize(uint32_t batch_size) {
    if (!loaded_) {
      throw std::runtime_error("batch context has no matrix");
    }
    if (batch_size == 0u || batch_size > kMaxBatchSize) {
      throw std::invalid_argument("invalid batch size");
    }

    std::vector<dpu_arguments_t> arguments(nr_dpus_);
    for (uint32_t d = 0; d < nr_dpus_; ++d) {
      const uint32_t global_row_start = d * rows_per_dpu_;
      const uint32_t local_rows =
          global_row_start < m_rows_
              ? std::min(rows_per_dpu_, m_rows_ - global_row_start)
              : 0u;
      arguments[d].n_size = block_cols_;
      arguments[d].n_size_pad = n_size_pad_;
      arguments[d].nr_rows = local_rows;
      arguments[d].max_rows = max_rows_;
      arguments[d].nr_blocks = blocks_;
      arguments[d].modulus = kPrime;
      arguments[d].aux_data_0 = batch_size;
    }

    uint32_t index = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(dpu_set_, dpu, index) {
      DPU_ASSERT(dpu_prepare_xfer(dpu, &arguments[index]));
    }
    DPU_ASSERT(dpu_push_xfer(dpu_set_, DPU_XFER_TO_DPU,
                             "DPU_INPUT_ARGUMENTS", 0,
                             sizeof(dpu_arguments_t), DPU_XFER_DEFAULT));
    batch_size_ = batch_size;
  }

  const std::vector<uint32_t>& AnswerPacked(
      const std::vector<std::vector<uint32_t>>& queries) {
    if (batch_size_ == 0u || queries.size() != batch_size_) {
      throw std::invalid_argument(
          "query count does not match configured batch size");
    }
    for (const auto& query : queries) {
      if (query.size() != n_cols_) {
        throw std::invalid_argument("query has the wrong length");
      }
    }

    const auto total_start = Clock::now();
    auto stage_start = Clock::now();
    for (uint32_t q = 0; q < batch_size_; ++q) {
      uint32_t* destination =
          packed_B_.data() + static_cast<size_t>(q) * elems_B_;
      if (n_size_pad_ == block_cols_) {
        std::memcpy(destination, queries[q].data(),
                    static_cast<size_t>(n_cols_) * sizeof(uint32_t));
      } else {
        for (uint32_t block = 0; block < blocks_; ++block) {
          std::memcpy(
              destination + static_cast<size_t>(block) * n_size_pad_,
              queries[q].data() + static_cast<size_t>(block) * block_cols_,
              static_cast<size_t>(block_cols_) * sizeof(uint32_t));
        }
      }
    }
    timing_.pack_ms = ElapsedMs(stage_start);

    stage_start = Clock::now();
    DPU_ASSERT(dpu_broadcast_to(
        dpu_set_, DPU_MRAM_HEAP_POINTER_NAME,
        static_cast<uint32_t>(bytes_A_), packed_B_.data(),
        batch_size_ * bytes_B_, DPU_XFER_DEFAULT));
    timing_.h2d_ms = ElapsedMs(stage_start);

    stage_start = Clock::now();
    DPU_ASSERT(dpu_launch(dpu_set_, DPU_SYNCHRONOUS));
    timing_.kernel_ms = ElapsedMs(stage_start);

    stage_start = Clock::now();
    uint32_t index = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(dpu_set_, dpu, index) {
      DPU_ASSERT(dpu_prepare_xfer(
          dpu, packed_C_.data() +
                   static_cast<size_t>(index) * kMaxBatchSize * elems_C_));
    }
    const size_t result_offset = bytes_A_ + batch_size_ * bytes_B_;
    DPU_ASSERT(dpu_push_xfer(
        dpu_set_, DPU_XFER_FROM_DPU, DPU_MRAM_HEAP_POINTER_NAME,
        result_offset, batch_size_ * bytes_C_, DPU_XFER_DEFAULT));
    timing_.d2h_ms = ElapsedMs(stage_start);
    timing_.total_ms = ElapsedMs(total_start);
    return packed_C_;
  }

  bool MatchesSequential(
      const std::vector<uint32_t>& batched,
      const std::vector<std::vector<uint32_t>>& sequential,
      size_t* mismatch_index = nullptr, uint32_t* got_value = nullptr,
      uint32_t* expected_value = nullptr) const {
    if (sequential.size() != batch_size_) {
      return false;
    }
    for (uint32_t d = 0; d < nr_dpus_; ++d) {
      const uint32_t global_row_start = d * rows_per_dpu_;
      if (global_row_start >= m_rows_) {
        break;
      }
      const uint32_t local_rows =
          std::min(rows_per_dpu_, m_rows_ - global_row_start);
      for (uint32_t q = 0; q < batch_size_; ++q) {
        const uint32_t* got =
            batched.data() +
            (static_cast<size_t>(d) * kMaxBatchSize + q) * elems_C_;
        const uint32_t* expected =
            sequential[q].data() + static_cast<size_t>(d) * elems_C_;
        for (uint32_t block = 0; block < blocks_; ++block) {
          for (uint32_t row = 0; row < local_rows; ++row) {
            const size_t i = static_cast<size_t>(block) * max_rows_ + row;
            if (got[i] != expected[i]) {
              if (mismatch_index != nullptr) {
                *mismatch_index =
                    (static_cast<size_t>(q) * nr_dpus_ + d) * elems_C_ + i;
              }
              if (got_value != nullptr) {
                *got_value = got[i];
              }
              if (expected_value != nullptr) {
                *expected_value = expected[i];
              }
              return false;
            }
          }
        }
      }
    }
    return true;
  }

  void ReportMismatches(
      const std::vector<uint32_t>& batched,
      const std::vector<std::vector<uint32_t>>& sequential) {
    // Called only after verification fails, outside all measured stages.
    // Summarize every affected device/query instead of hiding later failures
    // behind the first mismatching output.
    size_t total = 0;
    uint32_t d = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(dpu_set_, dpu, d) {
      const uint32_t global_row_start = d * rows_per_dpu_;
      if (global_row_start >= m_rows_) break;
      const uint32_t local_rows =
          std::min(rows_per_dpu_, m_rows_ - global_row_start);
      for (uint32_t q = 0; q < batch_size_; ++q) {
        const uint32_t* got = batched.data() +
            (static_cast<size_t>(d) * kMaxBatchSize + q) * elems_C_;
        const uint32_t* expected = sequential[q].data() +
            static_cast<size_t>(d) * elems_C_;
        size_t count = 0;
        for (uint32_t block = 0; block < blocks_; ++block) {
          for (uint32_t row = 0; row < local_rows; ++row) {
            const size_t i = static_cast<size_t>(block) * max_rows_ + row;
            if (got[i] == expected[i]) continue;
            if (count < 4) {
              std::cerr << "Mismatch: DPU=" << d << " query=" << q
                        << " block=" << block << " local_row=" << row
                        << " global_row=" << global_row_start + row
                        << " expected=" << expected[i] << " got=" << got[i]
                        << '\n';
            }
            ++count;
          }
        }
        if (count) {
          auto* unit = dpu_from_set(dpu);
          std::cerr << "Mismatch summary: DPU=" << d
                    << " rank=" << dpu_get_rank_id(dpu_get_rank(unit))
                    << " slice=" << unsigned(dpu_get_slice_id(unit))
                    << " member=" << unsigned(dpu_get_member_id(unit))
                    << " query=" << q << " mismatches=" << count
                    << '/' << uint64_t(blocks_) * local_rows << '\n';
          total += count;
        }
      }
    }
    std::cerr << "Total mismatches=" << total << '/'
              << uint64_t(batch_size_) * blocks_ * m_rows_ << '\n';
  }

  const Timing& LastTiming() const { return timing_; }
  void CheckMemory() {
    dpu_symbol_t errors_symbol{};
    DPU_ASSERT(dpu_get_symbol(program_, "BATCH_MEMORY_ERRORS", &errors_symbol));
    if (errors_symbol.size == 0 || errors_symbol.size % (4 * sizeof(uint32_t)))
      throw std::runtime_error("invalid memory-check symbol size");
    std::vector<uint32_t> errors(errors_symbol.size / sizeof(uint32_t));
    ConfigureBatchSize(1);
    uint32_t mode = 0x80000001u;
    DPU_ASSERT(dpu_broadcast_to(dpu_set_, "DPU_INPUT_ARGUMENTS",
                                offsetof(dpu_arguments_t, aux_data_0), &mode,
                                sizeof(mode), DPU_XFER_DEFAULT));
    DPU_ASSERT(dpu_launch(dpu_set_, DPU_SYNCHRONOUS));
    uint32_t index = 0;
    struct dpu_set_t dpu;
    bool failed = false;
    DPU_FOREACH(dpu_set_, dpu, index) {
      DPU_ASSERT(dpu_copy_from_symbol(dpu, errors_symbol, 0, errors.data(), errors_symbol.size));
      for (uint32_t t = 0; t < errors.size() / 4; ++t) {
        if (!errors[4*t]) continue;
        failed = true;
        std::cerr << "WRAM check DPU=" << index << " tasklet=" << t
                  << " errors=" << errors[4*t] << " addr=" << errors[4*t+1]
                  << " expected=" << errors[4*t+2] << " got=" << errors[4*t+3] << '\n';
      }
    }
    ConfigureBatchSize(1);
    if (failed) throw std::runtime_error("WRAM scratch memory test failed");
    std::cerr << "WRAM scratch memory test passed on " << nr_dpus_ << " DPUs\n";
  }
  void DiagnoseRow(uint32_t dpu_index, uint32_t query, uint32_t block,
                   uint32_t local_row, const emvp::Matrix& matrix,
                   const std::vector<uint32_t>& query_data) {
    // Read back the failing inputs; a baseline mismatch alone cannot prove
    // either an arithmetic error or faulty code generation.
    std::vector<uint32_t> a(n_size_pad_), b(n_size_pad_);
    std::vector<uint64_t> reference_code(code_bytes_ / 8), failing_code(code_bytes_ / 8);
    const dpu_symbol_t code_symbol{0x80000000u, code_bytes_};
    uint32_t index = 0;
    struct dpu_set_t dpu;
    DPU_FOREACH(dpu_set_, dpu, index) {
      if (index == 0)
        DPU_ASSERT(dpu_copy_from_symbol(dpu, code_symbol, 0,
                                        reference_code.data(), code_bytes_));
      if (index != dpu_index) continue;
      auto* unit = dpu_from_set(dpu);
      std::cerr << "Physical DPU: rank=" << dpu_get_rank_id(dpu_get_rank(unit))
                << " slice=" << unsigned(dpu_get_slice_id(unit))
                << " member=" << unsigned(dpu_get_member_id(unit)) << '\n';
      dpu_arguments_t arguments{};
      DPU_ASSERT(dpu_copy_from(dpu, "DPU_INPUT_ARGUMENTS", 0,
                               &arguments, sizeof(arguments)));
      size_t bad_arguments = 0;
      const auto check_argument = [&](const char* name, uint32_t got,
                                      uint32_t expected) {
        bad_arguments += got != expected;
        std::cerr << "Argument " << name << "=" << got
                  << " expected=" << expected << '\n';
      };
      const uint32_t global_row_start = dpu_index * rows_per_dpu_;
      const uint32_t local_rows = global_row_start < m_rows_
          ? std::min(rows_per_dpu_, m_rows_ - global_row_start) : 0u;
      check_argument("n_size", arguments.n_size, block_cols_);
      check_argument("n_size_pad", arguments.n_size_pad, n_size_pad_);
      check_argument("nr_rows", arguments.nr_rows, local_rows);
      check_argument("max_rows", arguments.max_rows, max_rows_);
      check_argument("nr_blocks", arguments.nr_blocks, blocks_);
      check_argument("modulus", arguments.modulus, kPrime);
      check_argument("aux_data_0", arguments.aux_data_0, batch_size_);
      std::cerr << "Argument mismatches=" << bad_arguments << '\n';
      uint32_t output_pair[2]{};
      const size_t c_offset = bytes_A_ + batch_size_ * bytes_B_ +
          query * bytes_C_ + (size_t(block) * max_rows_ + (local_row & ~1u)) * 4;
      DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, c_offset,
                               output_pair, sizeof(output_pair)));
      std::cerr << "Direct output readback=" << output_pair[local_row & 1u] << '\n';
      DPU_ASSERT(dpu_copy_from_symbol(dpu, code_symbol, 0,
                                      failing_code.data(), code_bytes_));
      size_t bad_code = 0;
      for (size_t i = 0; i < reference_code.size(); ++i) {
        if (reference_code[i] != failing_code[i]) {
          if (bad_code++ < 4)
            std::cerr << "IRAM difference at instruction " << i << ": ref="
                      << std::hex << reference_code[i] << " got=" << failing_code[i]
                      << std::dec << '\n';
        }
      }
      std::cerr << "IRAM differences in loaded " << code_bytes_ << " bytes: " << bad_code << '\n';
      const size_t a_offset = (size_t(block) * max_rows_ + local_row) * n_size_pad_ * 4;
      const size_t b_offset = bytes_A_ + query * bytes_B_ + size_t(block) * n_size_pad_ * 4;
      DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, a_offset,
                               a.data(), n_size_pad_ * 4));
      DPU_ASSERT(dpu_copy_from(dpu, DPU_MRAM_HEAP_POINTER_NAME, b_offset,
                               b.data(), n_size_pad_ * 4));
      size_t bad_a = 0, bad_b = 0;
      uint64_t device_sum = 0;
      const size_t row = size_t(dpu_index) * rows_per_dpu_ + local_row;
      for (uint32_t j = 0; j < block_cols_; ++j) {
        bad_a += a[j] != matrix.data[(size_t(block) * m_rows_ + row) * block_cols_ + j];
        bad_b += b[j] != query_data[size_t(block) * block_cols_ + j];
        device_sum += uint64_t(a[j]) * b[j];
        if (j < 8) {
          std::cerr << "Operand " << j << ": A=" << a[j]
                    << " B=" << b[j] << " product_mod_p="
                    << uint64_t(a[j]) * b[j] % kPrime << '\n';
        }
        if ((j + 1) % 256 == 0 || j + 1 == block_cols_) {
          uint64_t chunk = 0;
          for (uint32_t k = (j / 256) * 256; k <= j; ++k)
            chunk += uint64_t(a[k]) * b[k];
          std::cerr << "CPU chunk " << j / 256 << "=" << chunk % kPrime << '\n';
        }
      }
      std::cerr << "Readback: A mismatches=" << bad_a << ", B mismatches="
                << bad_b << ", dot(MRAM inputs)=" << device_sum % kPrime << '\n';
    }
  }
  uint32_t NumDpus() const { return nr_dpus_; }
  size_t ResultElementsPerDpu() const { return elems_C_; }

 private:
  struct dpu_set_t dpu_set_{};
  struct dpu_program_t* program_ = nullptr;  // Owned by dpu_set_.
  uint32_t code_bytes_ = 0;
  uint32_t nr_dpus_ = 0;
  bool allocated_ = false;
  bool loaded_ = false;

  uint32_t m_rows_ = 0;
  uint32_t n_cols_ = 0;
  uint32_t blocks_ = 0;
  uint32_t block_cols_ = 0;
  uint32_t n_size_pad_ = 0;
  uint32_t rows_per_dpu_ = 0;
  uint32_t max_rows_ = 0;
  uint32_t batch_size_ = 0;

  size_t elems_A_ = 0;
  size_t elems_B_ = 0;
  size_t elems_C_ = 0;
  size_t bytes_A_ = 0;
  size_t bytes_B_ = 0;
  size_t bytes_C_ = 0;

  std::vector<uint32_t> packed_B_;
  std::vector<uint32_t> packed_C_;
  Timing timing_;
};

struct SequentialRun {
  uint32_t batch_size = 0;
  int repetition = 0;
  Timing timing;
};

const SequentialRun& FindSequentialRun(
    const std::vector<SequentialRun>& runs, uint32_t batch_size,
    int repetition) {
  const auto found = std::find_if(
      runs.begin(), runs.end(), [&](const SequentialRun& run) {
        return run.batch_size == batch_size && run.repetition == repetition;
      });
  if (found == runs.end()) {
    throw std::runtime_error("missing sequential benchmark result");
  }
  return *found;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);

#ifdef _OPENMP
    omp_set_dynamic(0);
    // Match the existing PIM concurrency microbenchmark and avoid measuring
    // OpenMP team start-up for these small per-query packing loops.
    omp_set_num_threads(1);
#endif

    const uint32_t maximum_batch = options.batch_sizes.back();
    const uint64_t database_bytes =
        static_cast<uint64_t>(options.db_gib) << 30;
    const uint64_t row_bytes =
        static_cast<uint64_t>(options.l_cols) * sizeof(uint32_t);
    const uint64_t derived_rows = (database_bytes + row_bytes - 1u) / row_bytes;
    if (derived_rows > UINT32_MAX || options.l_cols > INT32_MAX)
      throw std::invalid_argument("derived shape exceeds parameter bounds");
    const uint32_t requested_rows = static_cast<uint32_t>(derived_rows);
    auto parameters = emvp::GetSlsnParams(
        kSecurityBits, kExpansionFactor, options.l_cols, requested_rows);
    if (options.rows) {
      parameters.m = options.rows;
      parameters.s = options.blocks;
      parameters.b = options.block_cols;
      if (uint64_t(parameters.s) * parameters.b > UINT32_MAX)
        throw std::invalid_argument("shape is too large");
      parameters.n = parameters.s * parameters.b;
    }
    if (!parameters.m || parameters.b > 65536 ||
        uint64_t(parameters.m) * parameters.n > UINT32_MAX / sizeof(uint32_t))
      throw std::invalid_argument("shape exceeds the generator/reference bounds");

    std::cerr << "Generating matrix " << parameters.m << " x "
              << parameters.n << " (s=" << parameters.s << ")...\n";
    auto matrix = emvp::GeneratePrimeFieldMatrix(
        parameters.m, parameters.n, kPrime, kSeed);
    if (options.replicate_row >= 0) {
      if (uint64_t(options.replicate_row) >= parameters.m)
        throw std::invalid_argument("replicate row outside matrix");
      const uint32_t cols = parameters.n / parameters.s;
      for (uint32_t block = 0; block < parameters.s; ++block) {
        const auto start = matrix.data.begin() +
            (size_t(block) * parameters.m + options.replicate_row) * cols;
        const std::vector<uint32_t> row(start, start + cols);
        for (uint32_t r = 0; r < parameters.m; ++r)
          std::copy(row.begin(), row.end(),
                    matrix.data.begin() + (size_t(block) * parameters.m + r) * cols);
      }
    }
    if (options.edge_values) {
      const uint32_t edges[] = {0, 1, 65535, 65536};
      for (size_t i = 0; i < matrix.data.size(); ++i)
        if ((i % 17) < 4) matrix.data[i] = edges[i % 17];
    }

    std::vector<std::vector<uint32_t>> queries;
    queries.reserve(maximum_batch);
    for (uint32_t q = 0; q < maximum_batch; ++q) {
      queries.push_back(emvp::RandomPrimeFieldVector(parameters.n, kPrime));
      if (options.edge_values) {
        const uint32_t edges[] = {65536, 0, 65535, 1};
        for (size_t i = 0; i < queries.back().size(); ++i)
          if ((i % 19) < 4) queries.back()[i] = edges[(i + q) % 4];
      }
    }

    std::vector<std::vector<uint32_t>> expected(maximum_batch);
    std::vector<SequentialRun> sequential_runs;
    uint32_t actual_dpus = 0;

    std::cerr << "Running optimized single-query baseline...\n";
    {
      emvp::PimContext baseline(options.nr_dpus,
                                options.baseline_binary.c_str());
      baseline.LoadMatrix(matrix, parameters.s, kPrime);
      actual_dpus = baseline.NumDpus();

      for (uint32_t q = 0; q < maximum_batch; ++q) {
        expected[q] = baseline.AnswerPacked(queries[q].data());
        if (options.cpu_check) {
          const uint32_t per_dpu = CeilDiv(parameters.m, actual_dpus);
          const uint32_t padded = RoundUp(per_dpu, 2);
          const uint32_t cols = parameters.n / parameters.s;
          for (uint32_t block = 0; block < parameters.s; ++block) {
            for (uint32_t row = 0; row < parameters.m; ++row) {
              uint64_t sum = 0;
              for (uint32_t col = 0; col < cols; ++col)
                sum += uint64_t(matrix.data[(size_t(block) * parameters.m + row) * cols + col]) *
                       queries[q][size_t(block) * cols + col];
              const size_t index = (size_t(row / per_dpu) * parameters.s + block) * padded + row % per_dpu;
              if (expected[q][index] != sum % kPrime)
                throw std::runtime_error("sequential baseline disagrees with CPU reference");
            }
          }
        }
      }

      for (uint32_t batch_size : options.batch_sizes) {
        for (int repetition = 1; repetition <= options.repetitions;
             ++repetition) {
          Timing aggregate;
          for (uint32_t q = 0; q < batch_size; ++q) {
            const auto check = baseline.AnswerPacked(queries[q].data());
            aggregate = aggregate + FromPimTiming(baseline.LastAnswerTiming());
            const uint32_t rows_per_dpu = CeilDiv(parameters.m, actual_dpus);
            const uint32_t padded = RoundUp(rows_per_dpu, 2);
            for (uint32_t row = 0; row < parameters.m; ++row) {
              for (uint32_t block = 0; block < parameters.s; ++block) {
                const size_t i = (size_t(row / rows_per_dpu) * parameters.s + block) * padded +
                                 row % rows_per_dpu;
                if (check[i] != expected[q][i])
                  throw std::runtime_error("sequential baseline is not repeatable at DPU " +
                      std::to_string(row / rows_per_dpu));
              }
            }
          }
          sequential_runs.push_back(
              SequentialRun{batch_size, repetition, aggregate});
        }
      }
    }

    std::cerr << "Loading experimental batch kernel: "
              << options.batch_binary << "...\n";
    FermatBatchContext batched(options.nr_dpus, options.batch_binary);
    if (batched.NumDpus() != actual_dpus) {
      throw std::runtime_error("baseline and batch runs allocated different "
                               "numbers of DPUs");
    }
    batched.LoadMatrix(matrix, parameters.s);
    if (options.memory_check) batched.CheckMemory();

    std::ofstream output_file;
    std::ostream* output = &std::cout;
    if (!options.output.empty()) {
      output_file.open(options.output);
      if (!output_file) {
        throw std::runtime_error("cannot open output: " + options.output);
      }
      output = &output_file;
    }

    *output
        << "batch_size,repetition,nr_dpus,verified,seq_total_ms,"
           "batch_total_ms,total_speedup,seq_pack_ms,batch_pack_ms,"
           "seq_h2d_ms,batch_h2d_ms,seq_kernel_ms,batch_kernel_ms,"
           "kernel_speedup,seq_d2h_ms,batch_d2h_ms,rows,blocks,block_cols,"
           "cpu_checked,edge_values,replicated_row,verified_outputs,"
           "seq_qps,batch_qps,seq_kernel_qps,batch_kernel_qps\n";

    for (uint32_t batch_size : options.batch_sizes) {
      std::vector<std::vector<uint32_t>> active_queries(
          queries.begin(), queries.begin() + batch_size);
      std::vector<std::vector<uint32_t>> active_expected(
          expected.begin(), expected.begin() + batch_size);

      batched.ConfigureBatchSize(batch_size);
      (void)batched.AnswerPacked(active_queries);  // Unmeasured warmup.

      for (int repetition = 1; repetition <= options.repetitions;
           ++repetition) {
        const auto& result = batched.AnswerPacked(active_queries);
        const Timing batch_timing = batched.LastTiming();
        size_t mismatch_index = 0;
        uint32_t got_value = 0;
        uint32_t expected_value = 0;
        const bool verified = batched.MatchesSequential(
            result, active_expected, &mismatch_index, &got_value,
            &expected_value);
        if (!verified) {
          batched.ReportMismatches(result, active_expected);
          const size_t elems_c = batched.ResultElementsPerDpu();
          const uint32_t mismatch_query = static_cast<uint32_t>(
              mismatch_index / (static_cast<size_t>(actual_dpus) * elems_c));
          const size_t within_query =
              mismatch_index % (static_cast<size_t>(actual_dpus) * elems_c);
          const uint32_t mismatch_dpu =
              static_cast<uint32_t>(within_query / elems_c);
          const size_t within_dpu = within_query % elems_c;
          const uint32_t rows_per_dpu =
              CeilDiv(parameters.m, actual_dpus);
          const uint32_t max_rows =
              std::max(2u, RoundUp(rows_per_dpu, 2u));
          const uint32_t mismatch_block =
              static_cast<uint32_t>(within_dpu / max_rows);
          const uint32_t local_row =
              static_cast<uint32_t>(within_dpu % max_rows);
          const uint32_t global_row = mismatch_dpu * rows_per_dpu + local_row;
          batched.DiagnoseRow(mismatch_dpu, mismatch_query, mismatch_block,
                              local_row, matrix, queries[mismatch_query]);
          const uint32_t block_cols = parameters.n / parameters.s;
          size_t matrix_high_count = 0;
          size_t query_high_count = 0;
          uint64_t cpu_sum = 0;
          for (uint32_t column = 0; column < block_cols; ++column) {
            const size_t matrix_index =
                static_cast<size_t>(mismatch_block) * parameters.m *
                    block_cols +
                static_cast<size_t>(global_row) * block_cols + column;
            const size_t query_index =
                static_cast<size_t>(mismatch_block) * block_cols + column;
            matrix_high_count += matrix.data[matrix_index] == 65536u;
            query_high_count +=
                queries[mismatch_query][query_index] == 65536u;
            cpu_sum += uint64_t(matrix.data[matrix_index]) *
                       queries[mismatch_query][query_index];
          }
          throw std::runtime_error(
              "batched output mismatch at flattened index " +
              std::to_string(mismatch_index) + " for batch size " +
              std::to_string(batch_size) + ": got " +
              std::to_string(got_value) + ", expected " +
              std::to_string(expected_value) + ", matrix_65536=" +
              std::to_string(matrix_high_count) + ", query_65536=" +
              std::to_string(query_high_count) + ", CPU=" +
              std::to_string(cpu_sum % kPrime) + ", DPU=" +
              std::to_string(mismatch_dpu) + ", query=" +
              std::to_string(mismatch_query) + ", block=" +
              std::to_string(mismatch_block) + ", local_row=" +
              std::to_string(local_row));
        }

        const Timing sequential_timing =
            FindSequentialRun(sequential_runs, batch_size, repetition).timing;
        if (!(sequential_timing.total_ms > 0.0) ||
            !(batch_timing.total_ms > 0.0) ||
            !(sequential_timing.kernel_ms > 0.0) ||
            !(batch_timing.kernel_ms > 0.0)) {
          throw std::runtime_error("cannot report throughput for nonpositive timings");
        }
        const double total_speedup =
            sequential_timing.total_ms / batch_timing.total_ms;
        const double kernel_speedup =
            sequential_timing.kernel_ms / batch_timing.kernel_ms;
        const double query_ms_scale = 1000.0 * batch_size;
        const double seq_qps = query_ms_scale / sequential_timing.total_ms;
        const double batch_qps = query_ms_scale / batch_timing.total_ms;
        const double seq_kernel_qps = query_ms_scale / sequential_timing.kernel_ms;
        const double batch_kernel_qps = query_ms_scale / batch_timing.kernel_ms;

        *output << batch_size << ',' << repetition << ',' << actual_dpus
                << ',' << (verified ? 1 : 0) << ',' << std::setprecision(10)
                << sequential_timing.total_ms << ',' << batch_timing.total_ms
                << ',' << total_speedup << ',' << sequential_timing.pack_ms
                << ',' << batch_timing.pack_ms << ','
                << sequential_timing.h2d_ms << ',' << batch_timing.h2d_ms
                << ',' << sequential_timing.kernel_ms << ','
                << batch_timing.kernel_ms << ',' << kernel_speedup << ','
                << sequential_timing.d2h_ms << ',' << batch_timing.d2h_ms
                << ',' << parameters.m << ',' << parameters.s << ',' << parameters.b
                << ',' << options.cpu_check << ',' << options.edge_values
                << ',' << options.replicate_row
                << ',' << uint64_t(batch_size) * parameters.m * parameters.s
                << ',' << seq_qps << ',' << batch_qps
                << ',' << seq_kernel_qps << ',' << batch_kernel_qps
                << '\n';
        output->flush();

        std::cerr << "batch=" << batch_size
                  << " repetition=" << repetition
                  << " total_speedup=" << total_speedup
                  << " kernel_speedup=" << kernel_speedup
                  << " batch_qps=" << batch_qps
                  << " verified=yes\n";
      }
    }
  } catch (const std::exception& exception) {
    std::cerr << "Error: " << exception.what() << '\n';
    return 1;
  }
  return 0;
}
