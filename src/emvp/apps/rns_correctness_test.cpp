// RNS boundary regression checks against independent scalar arithmetic.
#include "pim_accelerator.h"
#include "mvp/matrix.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef DPU_BINARY_DIR
#define DPU_BINARY_DIR "."
#endif

namespace {

constexpr uint32_t kPrime = 65537;
constexpr uint32_t kRows = 33;
constexpr uint32_t kBlocks = 3;
constexpr uint32_t kDpus = 4;
constexpr uint32_t kMaxResidue = 254;
static_assert(((1u << 24) - 1u) / (kMaxResidue * kMaxResidue) == 260u,
              "The default coprime basis permits at most 260 unreduced terms in 24 bits");

enum class Pattern { kAll254, kZero, kFieldMax, kRandomEdges };

const char* PatternName(Pattern pattern) {
  switch (pattern) {
    case Pattern::kAll254: return "all254";
    case Pattern::kZero: return "zero";
    case Pattern::kFieldMax: return "field_max";
    case Pattern::kRandomEdges: return "random_edges";
  }
  return "unknown";
}

uint32_t Sample(Pattern pattern, size_t index, std::mt19937_64* random) {
  switch (pattern) {
    case Pattern::kAll254: return 254;
    case Pattern::kZero: return 0;
    case Pattern::kFieldMax: return kPrime - 1;
    case Pattern::kRandomEdges:
      switch (index % 17) {
        case 0: return 0;
        case 1: return 1;
        case 2: return kPrime - 1;
        case 3: return 254;
        default: return static_cast<uint32_t>((*random)() % kPrime);
      }
  }
  return 0;
}

std::vector<uint32_t> ScalarOracle(const emvp::Matrix& matrix,
                                  const std::vector<uint32_t>& query,
                                  uint32_t block_cols) {
  std::vector<uint32_t> result(static_cast<size_t>(kBlocks) * kRows);
  for (uint32_t block = 0; block < kBlocks; ++block) {
    for (uint32_t row = 0; row < kRows; ++row) {
      const size_t matrix_base =
          (static_cast<size_t>(block) * kRows + row) * block_cols;
      const size_t query_base = static_cast<size_t>(block) * block_cols;
      unsigned __int128 sum = 0;
      for (uint32_t col = 0; col < block_cols; ++col) {
        sum += static_cast<unsigned __int128>(matrix.data[matrix_base + col]) *
               query[query_base + col];
      }
      result[static_cast<size_t>(block) * kRows + row] =
          static_cast<uint32_t>(sum % kPrime);
    }
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 2)
      throw std::invalid_argument("Usage: rns_correctness_test [dpu_gemv_rns.bin]");
    const std::string binary = argc == 2 ? argv[1]
        : std::string(DPU_BINARY_DIR) + "/dpu_gemv_rns.bin";
    // PimContext selects the RNS packing layout using this filename marker.
    if (binary.find("dpu_gemv_rns") == std::string::npos)
      throw std::invalid_argument("RNS binary path must contain dpu_gemv_rns");
    // A caller's prime-only mode must not hide the modulus-255 regression.
    if (setenv("EMVP_PIM_RNS_MODULI_MODE", "coprime", 1) != 0)
      throw std::runtime_error("Could not select the coprime RNS basis");

    emvp::PimContext pim(kDpus, binary.c_str());
    if (pim.NumDpus() != kDpus)
      throw std::runtime_error("Expected an allocation of exactly four DPUs");
    uint64_t comparisons = 0;
    uint64_t mismatches = 0;
    uint32_t cases = 0;
    bool printed_basis = false;
    for (uint32_t width : {260u, 261u, 262u, 263u, 264u, 265u,
                           266u, 267u, 268u, 269u, 1024u}) {
      const uint64_t mismatches_before = mismatches;
      for (Pattern pattern : {Pattern::kAll254, Pattern::kZero,
                              Pattern::kFieldMax, Pattern::kRandomEdges}) {
        std::mt19937_64 random(0x524E53424F554E44ULL + width * 17u +
                              static_cast<uint32_t>(pattern));
        emvp::Matrix matrix(kRows, kBlocks * width);
        std::vector<uint32_t> query(kBlocks * width);
        for (size_t i = 0; i < matrix.data.size(); ++i)
          matrix.data[i] = Sample(pattern, i, &random);
        for (size_t i = 0; i < query.size(); ++i)
          query[i] = Sample(pattern, i, &random);
        const auto expected = ScalarOracle(matrix, query, width);

        pim.LoadMatrix(matrix, kBlocks, kPrime);
        const auto moduli = pim.RnsModuli();
        if (std::find(moduli.begin(), moduli.end(), 255u) == moduli.end())
          throw std::runtime_error("Regression test requires modulus 255 in the RNS basis");
        if (!printed_basis) {
          std::cout << "RNS regression: p=" << kPrime << " rows=" << kRows
                    << " blocks=" << kBlocks << " dpus=" << pim.NumDpus()
                    << " moduli=";
          for (uint32_t modulus : moduli) std::cout << ' ' << modulus;
          std::cout << '\n';
          printed_basis = true;
        }
        const auto got = pim.Answer(query.data());
        if (got.size() != expected.size())
          throw std::runtime_error("RNS output length differs from scalar oracle");
        for (size_t i = 0; i < got.size(); ++i) {
          ++comparisons;
          if (got[i] != expected[i]) {
            if (mismatches < 12)
              std::cerr << "MISMATCH b=" << width << " pattern=" << PatternName(pattern)
                        << " block=" << i / kRows << " row=" << i % kRows
                        << " expected=" << expected[i] << " got=" << got[i] << '\n';
            ++mismatches;
          }
        }
        ++cases;
      }
      std::cout << (mismatches == mismatches_before ? "[PASS]" : "[FAIL]")
                << " b=" << width << " patterns=4 mismatches="
                << mismatches - mismatches_before << '\n';
    }
    std::cout << "RESULT status=" << (mismatches == 0 ? "PASS" : "FAIL")
              << " cases=" << cases << " compared=" << comparisons
              << " mismatches=" << mismatches << '\n';
    return mismatches == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "rns_correctness_test: " << error.what() << '\n';
    return 1;
  }
}
