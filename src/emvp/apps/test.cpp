#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#ifdef ENABLE_PIM
#include "pim_accelerator.h"
#endif

#include "mvp/mvp.h"
#include "ring_slsn_mvp.h"
#include "utils.h"

struct TestCase {
  uint32_t m;
  uint32_t l;
  uint32_t k;
  uint32_t s;
  uint32_t p;
  int64_t seed;
  uint32_t queries;
};

std::vector<uint32_t> RandomVector(uint32_t n, uint32_t p, int64_t seed) {
  std::vector<uint32_t> out(n);
  std::mt19937_64 rng(static_cast<uint64_t>(seed));
  std::uniform_int_distribution<uint32_t> dist(0, p - 1);
  for (uint32_t& value : out) {
    value = dist(rng);
  }
  return out;
}

bool ExpectEqual(const std::vector<uint32_t>& got,
                 const std::vector<uint32_t>& expected,
                 const char* label) {
  if (got.size() != expected.size()) {
    std::cerr << "[FAIL] " << label << " size mismatch: got=" << got.size()
              << " expected=" << expected.size() << '\n';
    return false;
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (got[i] != expected[i]) {
      std::cerr << "[FAIL] " << label << " mismatch at index " << i
                << ": got=" << got[i] << " expected=" << expected[i]
                << '\n';
      return false;
    }
  }
  return true;
}

bool RunCase(const TestCase& tc) {
  const uint32_t n = tc.l + tc.k;
  if (n % tc.s != 0) {
    std::cerr << "[FAIL] invalid test case: n must be divisible by s\n";
    return false;
  }

  emvp::SlsnParams params(tc.p);
  params.m = tc.m;
  params.l = tc.l;
  params.k = tc.k;
  params.n = n;
  params.s = tc.s;
  params.b = n / tc.s;

  emvp::RingSlsnMVP slsn(params);
  const emvp::Matrix matrix =
      emvp::GeneratePrimeFieldMatrix(tc.m, tc.l, tc.p, tc.seed);
  emvp::SecretKey sk = slsn.KeyGen(emvp::Key128FromSeed(static_cast<uint64_t>(tc.seed)));
  emvp::Matrix encoded(tc.m, n);
  slsn.EncodeWithTdmSliceInto(sk, matrix, /*slice_num=*/0,
                              encoded.data.data());

#ifdef ENABLE_PIM
  auto pim = std::make_unique<emvp::PimContext>(0u, nullptr);
  pim->LoadMatrix(encoded, tc.s, tc.p);
#endif

  for (uint32_t qi = 0; qi < tc.queries; ++qi) {
    const std::vector<uint32_t> query =
        RandomVector(tc.l, tc.p, tc.seed + 101 + qi);
    auto [client_query, aux] = slsn.Query(sk, query);
    const std::vector<uint32_t> response = slsn.Answer(encoded, client_query);
    const std::vector<uint32_t> decoded = slsn.Decode(sk, response, aux);

    std::vector<uint32_t> target(tc.m, 0);
    MatVecProduct(matrix.data.data(), query.data(), target.data(), tc.m, tc.l,
                  tc.p);
    if (!ExpectEqual(decoded, target, "Decode")) {
      return false;
    }

#ifdef ENABLE_PIM
    if (!ExpectEqual(pim->AnswerView(client_query.vec.data()), response,
                     "PIM Answer")) {
      return false;
    }
#endif
  }

  std::cout << "[PASS] m=" << tc.m << " l=" << tc.l << " k=" << tc.k
            << " s=" << tc.s << " p=" << tc.p
            << " queries=" << tc.queries;
#ifdef ENABLE_PIM
  std::cout << " pim=on";
#endif
  std::cout << '\n';
  return true;
}


int main() {
  const TestCase cases[] = {
      {256, 256, 16, 2, 65537u, 1, 2},
      {512, 512, 64, 8, 65537u, 13, 3},
  };

  for (const TestCase& tc : cases) {
    if (!RunCase(tc)) {
      return 1;
    }
  }

  std::cout << "All tests passed.\n";
  return 0;
}
