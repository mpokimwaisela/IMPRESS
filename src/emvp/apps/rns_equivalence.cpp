#include "pim_accelerator.h"
#include "mvp/matrix.h"
#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string GetArg(int argc, char** argv, const std::string& key,
                   const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
}

std::vector<uint32_t> RandomVector(uint32_t n, uint32_t p, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<uint32_t> dist(0, p - 1);
  std::vector<uint32_t> result(n);
  for (auto& value : result) value = dist(rng);
  return result;
}

int32_t SignedScore(uint32_t value, uint32_t p) {
  return value <= (p - 1) / 2
      ? static_cast<int32_t>(value)
      : static_cast<int32_t>(value) - static_cast<int32_t>(p);
}

std::vector<int> TopK(const std::vector<uint32_t>& scores, uint32_t p, int k) {
  std::vector<int> ids(scores.size());
  std::iota(ids.begin(), ids.end(), 0);
  const int use = std::min(k, static_cast<int>(ids.size()));
  std::partial_sort(ids.begin(), ids.begin() + use, ids.end(),
                    [&](int a, int b) {
    const int32_t sa = SignedScore(scores[a], p);
    const int32_t sb = SignedScore(scores[b], p);
    return sa != sb ? sa > sb : a < b;
  });
  ids.resize(use);
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  constexpr uint32_t p = 65537;
  constexpr uint32_t b = 1024;
  const uint32_t m = static_cast<uint32_t>(
      std::stoul(GetArg(argc, argv, "--rows", "1024")));
  const uint32_t s = static_cast<uint32_t>(
      std::stoul(GetArg(argc, argv, "--blocks", "61")));
  const uint32_t queries = static_cast<uint32_t>(
      std::stoul(GetArg(argc, argv, "--queries", "10")));
  const uint32_t dpus = static_cast<uint32_t>(
      std::stoul(GetArg(argc, argv, "--dpus", "64")));
  const std::string out_path = GetArg(
      argc, argv, "--out", "benchmarks/approximation/rns_equivalence.csv");
  const uint32_t n = s * b;

  try {
    std::cout << "Generating " << m << " x " << n
              << " finite-field validation matrix...\n";
    const emvp::Matrix matrix = emvp::GeneratePrimeFieldMatrix(m, n, p, 731);
    std::vector<std::vector<uint32_t>> inputs;
    inputs.reserve(queries);
    for (uint32_t qi = 0; qi < queries; ++qi)
      inputs.push_back(RandomVector(n, p, 9001 + qi));

    std::vector<std::vector<uint32_t>> native_results;
    native_results.reserve(queries);
    {
      const std::string native_binary =
          std::string(DPU_BINARY_DIR) + "/dpu_gemv_fermat.bin";
      emvp::PimContext native(dpus, native_binary.c_str());
      native.LoadMatrix(matrix, s, p);
      for (const auto& input : inputs)
        native_results.push_back(native.Answer(input.data()));
    }

    uint64_t scores_compared = 0;
    uint64_t mismatches = 0;
    uint32_t max_abs_difference = 0;
    uint64_t topk_matches = 0;
    std::vector<uint32_t> moduli;
    {
      const std::string rns_binary =
          std::string(DPU_BINARY_DIR) + "/dpu_gemv_rns.bin";
      emvp::PimContext rns(dpus, rns_binary.c_str());
      rns.LoadMatrix(matrix, s, p);
      moduli = rns.RnsModuli();
      for (uint32_t qi = 0; qi < queries; ++qi) {
        const auto rns_result = rns.Answer(inputs[qi].data());
        const auto& native_result = native_results[qi];
        if (rns_result.size() != native_result.size())
          throw std::runtime_error("native/RNS output size mismatch");
        for (size_t i = 0; i < rns_result.size(); ++i) {
          const uint32_t a = rns_result[i];
          const uint32_t b_value = native_result[i];
          const uint32_t difference = a > b_value ? a - b_value : b_value - a;
          max_abs_difference = std::max(max_abs_difference, difference);
          mismatches += (a != b_value);
          ++scores_compared;
        }
        topk_matches += (TopK(rns_result, p, 10) ==
                         TopK(native_result, p, 10));
      }
    }

    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot open output: " + out_path);
    out << "p,b,rows,blocks,cols,queries,dpus,rns_moduli,scores_compared,"
           "mismatches,max_abs_difference,top10_matching_queries,"
           "top10_agreement\n";
    out << p << ',' << b << ',' << m << ',' << s << ',' << n << ','
        << queries << ',' << dpus << ",\"";
    for (size_t i = 0; i < moduli.size(); ++i) {
      if (i) out << ' ';
      out << moduli[i];
    }
    out << "\"," << scores_compared << ',' << mismatches << ','
        << max_abs_difference << ',' << topk_matches << ','
        << (queries == 0 ? 0.0
                         : static_cast<double>(topk_matches) / queries)
        << '\n';
    std::cout << "Compared " << scores_compared << " scores: mismatches="
              << mismatches << ", max difference=" << max_abs_difference
              << ", top-10 agreement=" << topk_matches << '/' << queries
              << "\nWrote " << out_path << '\n';
    return mismatches == 0 && topk_matches == queries ? 0 : 2;
  } catch (const std::exception& error) {
    std::cerr << "rns_equivalence: " << error.what() << '\n';
    return 1;
  }
}
