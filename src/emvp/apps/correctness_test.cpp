#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <algorithm>
#include <vector>

#ifdef ENABLE_PIM
#include "pim_accelerator.h"
#endif

#include "slsn_mvp.h"
#include "utils.h"

namespace {

struct TestCase {
  uint32_t m;
  uint32_t l;
  uint32_t k;
  uint32_t s;
  uint32_t p;
  int64_t seed;
  uint32_t queries;
};

struct Options {
  bool check_pim = false;
  std::string pim_binary;
  uint32_t nr_dpus = 0u;
  bool use_all_dpus = true;
};

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program
            << " [--check-pim] [--pim-binary PATH] [--dpus N | --all-dpus]\n";
}

bool ParsePositiveU32(const char* arg, uint32_t* value) {
  const unsigned long parsed = std::strtoul(arg, nullptr, 10);
  if (parsed == 0ul || parsed > UINT32_MAX) {
    return false;
  }
  *value = static_cast<uint32_t>(parsed);
  return true;
}

bool ParseOptions(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return false;
    }
    if (arg == "--check-pim") {
      options->check_pim = true;
      continue;
    }
    if (arg == "--pim-binary") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for --pim-binary\n";
        return false;
      }
      options->pim_binary = argv[++i];
      continue;
    }
    if (arg == "--dpus") {
      if (i + 1 >= argc || !ParsePositiveU32(argv[i + 1], &options->nr_dpus)) {
        std::cerr << "Invalid value for --dpus\n";
        return false;
      }
      options->use_all_dpus = false;
      ++i;
      continue;
    }
    if (arg == "--all-dpus") {
      options->nr_dpus = 0u;
      options->use_all_dpus = true;
      continue;
    }
    std::cerr << "Unknown option: " << arg << '\n';
    PrintUsage(argv[0]);
    return false;
  }
  return true;
}

std::vector<uint32_t> MakeDeterministicVector(uint32_t n, uint32_t p, int64_t seed) {
  std::vector<uint32_t> v(n, 0);
  std::mt19937_64 rng(static_cast<uint64_t>(seed));
  std::uniform_int_distribution<uint32_t> dist(0, p - 1);
  for (uint32_t& x : v) {
    x = dist(rng);
  }
  return v;
}

std::vector<uint32_t> ComputeCleartextMatVec(const emvp::Matrix& matrix,
                                             const std::vector<uint32_t>& vec,
                                             uint32_t p) {
  std::vector<uint32_t> target(matrix.rows, 0);
  for (uint32_t row = 0; row < matrix.rows; ++row) {
    unsigned __int128 acc = 0;
    const uint32_t* row_ptr = matrix.data.data() + static_cast<size_t>(row) * matrix.cols;
    for (uint32_t col = 0; col < matrix.cols; ++col) {
      acc += static_cast<unsigned __int128>(row_ptr[col]) * vec[col];
    }
    target[row] = static_cast<uint32_t>(acc % p);
  }
  return target;
}

bool CompareResponse(const std::vector<uint32_t>& got,
                     const std::vector<uint32_t>& expected,
                     const char* label,
                     uint32_t query_index) {
  if (got.size() != expected.size()) {
    std::cerr << "[FAIL] " << label << " size mismatch for query#" << query_index
              << ": got=" << got.size() << " expected=" << expected.size() << '\n';
    return false;
  }

  for (size_t idx = 0; idx < expected.size(); ++idx) {
    if (got[idx] != expected[idx]) {
      std::cerr << "[FAIL] " << label << " mismatch at response index " << idx
                << " for query#" << query_index
                << ": expected=" << expected[idx]
                << " got=" << got[idx] << '\n';
      return false;
    }
  }
  return true;
}

bool RunCase(const TestCase& tc, const Options& options) {
  const uint32_t n = tc.k + tc.l;
  if (n % tc.s != 0) {
    std::cerr << "[FAIL] n % s != 0 for test case\n";
    return false;
  }
  const uint32_t b = n / tc.s;

  emvp::SlsnParams params(tc.p);
  params.m = tc.m;
  params.l = tc.l;
  params.k = tc.k;
  params.n = n;
  params.s = tc.s;
  params.b = b;

  emvp::SlsnMVP slsn(params);
  const emvp::Matrix matrix =
      emvp::GeneratePrimeFieldMatrix(tc.m, tc.l, tc.p, tc.seed);

  emvp::SecretKey sk = slsn.KeyGen(tc.seed);
  const std::vector<uint32_t> tdm = slsn.GenerateTDM(sk);
  const emvp::Matrix encoded = slsn.Encode(sk, matrix, tdm);

  std::vector<emvp::SlsnQuery> client_queries;
  std::vector<emvp::SlsnAux> aux_list;
  std::vector<std::vector<uint32_t>> cpu_responses;
  std::vector<std::vector<uint32_t>> expected_decoded;
  client_queries.reserve(tc.queries);
  aux_list.reserve(tc.queries);
  cpu_responses.reserve(tc.queries);
  expected_decoded.reserve(tc.queries);

  for (uint32_t qi = 0; qi < tc.queries; ++qi) {
    const std::vector<uint32_t> query =
        MakeDeterministicVector(tc.l, tc.p, tc.seed + 101 + qi);

    auto [client_query, aux] = slsn.Query(sk, query);
    const std::vector<uint32_t> response = slsn.Answer(encoded, client_query);
    const std::vector<uint32_t> decoded = slsn.Decode(sk, response, aux);

    const std::vector<uint32_t> target = ComputeCleartextMatVec(matrix, query, tc.p);

    if (decoded.size() != target.size()) {
      std::cerr << "[FAIL] Size mismatch: decoded=" << decoded.size()
                << " target=" << target.size() << '\n';
      return false;
    }

    for (size_t row = 0; row < target.size(); ++row) {
      if (decoded[row] != target[row]) {
        std::cerr << "[FAIL] Mismatch at row " << row
                  << " (case m=" << tc.m << ", l=" << tc.l << ", k=" << tc.k
                  << ", s=" << tc.s << ", seed=" << tc.seed << ", query#" << qi << "): "
                  << "expected=" << target[row]
                  << " got=" << decoded[row] << '\n';
        return false;
      }
    }

    client_queries.push_back(std::move(client_query));
    aux_list.push_back(std::move(aux));
    cpu_responses.push_back(std::move(response));
    expected_decoded.push_back(target);
  }

  std::vector<uint32_t> query_batch(static_cast<size_t>(tc.queries) * n, 0u);
  for (uint32_t qi = 0; qi < tc.queries; ++qi) {
    std::copy(client_queries[qi].vec.begin(), client_queries[qi].vec.end(),
              query_batch.begin() + static_cast<size_t>(qi) * n);
  }

  std::vector<uint32_t> cpu_batch_out(static_cast<size_t>(tc.queries) * tc.s * tc.m,
                                      0u);
  slsn.AnswerBatch(encoded, query_batch.data(), tc.queries, cpu_batch_out.data());

  for (uint32_t qi = 0; qi < tc.queries; ++qi) {
    std::vector<uint32_t> batch_response(cpu_responses[qi].size(), 0u);
    std::copy(cpu_batch_out.begin() + static_cast<size_t>(qi) * tc.s * tc.m,
              cpu_batch_out.begin() + static_cast<size_t>(qi + 1u) * tc.s * tc.m,
              batch_response.begin());
    if (!CompareResponse(batch_response, cpu_responses[qi], "CPU AnswerBatch", qi)) {
      return false;
    }
  }

  std::vector<uint32_t> decode_batch_out(static_cast<size_t>(tc.queries) * tc.m, 0u);
  slsn.DecodeBatch(sk,
                   cpu_batch_out.data(),
                   tc.queries,
                   static_cast<size_t>(tc.s) * tc.m,
                   aux_list,
                   decode_batch_out.data());
  for (uint32_t qi = 0; qi < tc.queries; ++qi) {
    std::vector<uint32_t> batch_decoded(tc.m, 0u);
    std::copy(decode_batch_out.begin() + static_cast<size_t>(qi) * tc.m,
              decode_batch_out.begin() + static_cast<size_t>(qi + 1u) * tc.m,
              batch_decoded.begin());
    if (!CompareResponse(batch_decoded, expected_decoded[qi], "CPU DecodeBatch", qi)) {
      return false;
    }
  }

#ifdef ENABLE_PIM
  if (options.check_pim) {
    emvp::PimContext pim_ctx(options.use_all_dpus ? 0u : options.nr_dpus,
                             options.pim_binary.empty()
                                 ? nullptr
                                 : options.pim_binary.c_str());
    pim_ctx.LoadMatrix(encoded, tc.s, tc.p);

    for (uint32_t qi = 0; qi < tc.queries; ++qi) {
      const std::vector<uint32_t>& pim_response =
          pim_ctx.AnswerView(client_queries[qi].vec.data());
      if (!CompareResponse(pim_response, cpu_responses[qi], "PIM AnswerView", qi)) {
        return false;
      }
    }

    std::vector<uint32_t> batch_out(static_cast<size_t>(tc.queries) * tc.s * tc.m, 0u);
    pim_ctx.AnswerBatch(query_batch.data(), tc.queries, batch_out.data());

    for (uint32_t qi = 0; qi < tc.queries; ++qi) {
      std::vector<uint32_t> batch_response(cpu_responses[qi].size(), 0u);
      std::copy(batch_out.begin() + static_cast<size_t>(qi) * tc.s * tc.m,
                batch_out.begin() + static_cast<size_t>(qi + 1u) * tc.s * tc.m,
                batch_response.begin());
      if (!CompareResponse(batch_response, cpu_responses[qi], "PIM AnswerBatch", qi)) {
        return false;
      }
    }
  }
#else
  if (options.check_pim) {
    std::cerr << "[FAIL] --check-pim requested but ENABLE_PIM is off\n";
    return false;
  }
#endif

  std::cout << "[PASS] m=" << tc.m
            << " l=" << tc.l
            << " k=" << tc.k
            << " s=" << tc.s
            << " queries=" << tc.queries;
  if (options.check_pim) {
    std::cout << " pim=on";
  }
  std::cout << '\n';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!ParseOptions(argc, argv, &options)) {
    return 1;
  }

  const std::vector<TestCase> cases = {
      // Mirrors Go TestSlsnMVPComplete shape.
      TestCase{1u << 10, 1u << 10, 1u << 4, 2, 65537, 1, 3},
      // Same shape with a larger batch to exercise AnswerBatch indexing.
      TestCase{1u << 10, 1u << 10, 1u << 4, 2, 65537, 11, 8},
      // Additional non-trivial block split case.
      TestCase{1u << 9, 1u << 9, 64, 8, 65537, 3, 3},
      // Larger batch on a deeper block split.
      TestCase{1u << 9, 1u << 9, 64, 8, 65537, 13, 8},
      // // Large benchmark dimensions: m=97657, l=12288, n=15480, s=86
      // TestCase{97657, 12288, 3192, 86, 65537, 42, 2},
  };

  for (const TestCase& tc : cases) {
    if (!RunCase(tc, options)) {
      return 1;
    }
  }

  std::cout << "All correctness checks passed.\n";
  return 0;
}
