#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "emvp_cc/slsn_mvp.h"
#include "emvp_cc/utils.h"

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

std::vector<uint32_t> MakeDeterministicVector(uint32_t n, uint32_t p, int64_t seed) {
  std::vector<uint32_t> v(n, 0);
  std::mt19937_64 rng(static_cast<uint64_t>(seed));
  std::uniform_int_distribution<uint32_t> dist(0, p - 1);
  for (uint32_t& x : v) {
    x = dist(rng);
  }
  return v;
}

std::vector<uint32_t> ComputeCleartextMatVec(const emvpcc::Matrix& matrix,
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

bool RunCase(const TestCase& tc) {
  const uint32_t n = tc.k + tc.l;
  if (n % tc.s != 0) {
    std::cerr << "[FAIL] n % s != 0 for test case\n";
    return false;
  }
  const uint32_t b = n / tc.s;

  emvpcc::SlsnParams params(tc.p);
  params.m = tc.m;
  params.l = tc.l;
  params.k = tc.k;
  params.n = n;
  params.s = tc.s;
  params.b = b;

  emvpcc::SlsnMVP slsn(params);
  const emvpcc::Matrix matrix =
      emvpcc::GeneratePrimeFieldMatrix(tc.m, tc.l, tc.p, tc.seed);

  emvpcc::SecretKey sk = slsn.KeyGen(tc.seed);
  const std::vector<uint32_t> tdm = slsn.GenerateTDM(sk);
  const emvpcc::Matrix encoded = slsn.Encode(sk, matrix, tdm);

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
  }

  std::cout << "[PASS] m=" << tc.m
            << " l=" << tc.l
            << " k=" << tc.k
            << " s=" << tc.s
            << " queries=" << tc.queries << '\n';
  return true;
}

}  // namespace

int main() {
  const std::vector<TestCase> cases = {
      // Mirrors Go TestSlsnMVPComplete shape.
      TestCase{1u << 10, 1u << 10, 1u << 4, 2, 65537, 1, 3},
      // Additional non-trivial block split case.
      TestCase{1u << 9, 1u << 9, 64, 8, 65537, 3, 3},
  };

  for (const TestCase& tc : cases) {
    if (!RunCase(tc)) {
      return 1;
    }
  }

  std::cout << "All correctness checks passed.\n";
  return 0;
}
