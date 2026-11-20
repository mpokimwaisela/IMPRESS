// Compare the Fermat PIM kernel (matrix stored as uint32 in MRAM) with the
// uint16 variant (dpu_gemv_fermat16) on the same random encoded matrix and
// queries. Both results are checked against the CPU product; reports the
// median per-query DPU kernel time and full Answer time.
//
// Usage: pim_u16_compare [db_gib ...]      (default: 1 5 10)
//   QUERIES=<n>   timed queries per kernel (default 20)
//   DPUS=<n>      allocate only the first n DPUs (default all)
//   PRIME=<p>     field prime (default 65537; fermat kernels need 65537,
//                 dpu_gemv_p24 any p < 2^24, dpu_gemv_rns any p)
//   DB sizes follow BM_PimAnswerDbPreset: m = 16384 * gib rows, l = 16384.
//
// Prime sweep (fixed matrix shape, several primes):
//   SHAPE=m,n,s   one matrix shape instead of the db_gib presets (e.g. an IVF
//                 state's rows x columns with s blocks)
//   PRIMES=p,...  primes to run (overrides PRIME); kernels that do not support
//                 a prime are skipped (fermat: p = 65537 only, p24: p <= 2^24)
//   CSV=<path>    also append one row per (prime, kernel) to this CSV
//
// KERNELS may include cpu_fflas: the CPU_FFLAS baseline on the same matrix
// and queries (fflas builds only): payload converted once to double for
// p <= 2^26.5 (Modular<double>, as the search server does) or to int64 above
// (Modular<int64_t>, FFLAS's field for those primes); Answer = one fgemv per
// block on OMP_NUM_THREADS threads. Run it on its own (no DPUs are used).
// BATCHES=1,2,... (with cpu_fflas, double path): also time batched Answers,
// B queries per pass (one fgemm per block), each checked per query against
// the single-query result; CSV kernel cpu_fflas_b<B>, times per pass.

#include "pim_accelerator.h"
#include "mvp/matrix.h"
#include "mvp/mvp.h"
#include "utils/utils.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

uint32_t kP = 65537u;  // PRIME=<p> overrides
constexpr uint32_t kL = 16384u;

uint64_t SplitMix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

void FillField(uint32_t* data, size_t n, uint64_t seed) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < n; ++i) {
    data[i] = static_cast<uint32_t>(SplitMix(seed + i) % kP);
  }
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

double Mean(const std::vector<double>& v) {
  double sum = 0.0;
  for (double x : v) sum += x;
  return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
}

std::vector<std::string> SplitCsv(const std::string& list) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= list.size()) {
    const size_t comma = list.find(',', pos);
    std::string item = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!item.empty()) out.push_back(item);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

// Whether a DPU kernel supports field prime p.
bool Supports(const std::string& kernel, uint32_t p) {
  if (kernel.find("fermat") != std::string::npos) return p == 65537u;
  if (kernel.find("p24") != std::string::npos) return p <= (1u << 24);
  return true;
}

struct Shape {
  std::string label;
  uint32_t m, n, s;
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> gibs;
  for (int i = 1; i < argc; ++i) gibs.push_back(std::atoi(argv[i]));
  if (gibs.empty()) gibs = {1, 5, 10};
  if (const char* p_env = std::getenv("PRIME")) kP = static_cast<uint32_t>(std::atoll(p_env));
  std::vector<uint32_t> primes{kP};
  if (const char* ps = std::getenv("PRIMES")) {
    primes.clear();
    for (const auto& t : SplitCsv(ps)) primes.push_back(static_cast<uint32_t>(std::atoll(t.c_str())));
  }
  std::vector<Shape> shapes;
  if (const char* sh = std::getenv("SHAPE")) {
    const auto t = SplitCsv(sh);
    if (t.size() != 3) {
      std::fprintf(stderr, "SHAPE must be m,n,s\n");
      return 2;
    }
    shapes.push_back({"shape", static_cast<uint32_t>(std::atol(t[0].c_str())),
                      static_cast<uint32_t>(std::atol(t[1].c_str())),
                      static_cast<uint32_t>(std::atol(t[2].c_str()))});
  } else {
    for (int gib : gibs) {
      const uint32_t m = 16384u * static_cast<uint32_t>(gib);
      const auto prm = emvp::GetSlsnParams(128.0, 1.25, kL, m);
      shapes.push_back({std::to_string(gib), m, prm.n, prm.s});
    }
  }
  FILE* csv = nullptr;
  if (const char* c = std::getenv("CSV")) {
    csv = std::fopen(c, "a");
    if (csv && std::ftell(csv) == 0) {
      std::fprintf(csv, "shape,m,n,s,b,prime,kernel,load_ms,mram_mib,kernel_ms_mean,"
                        "kernel_ms_median,answer_ms_mean,answer_ms_median,queries,correct,"
                        "bytes_per_elem,dpus\n");
    }
  }
  const char* q_env = std::getenv("QUERIES");
  const int queries = q_env ? std::max(1, std::atoi(q_env)) : 20;
  // KERNELS=a,b,...  DPU binaries to compare (default: uint32 and uint16 kernels)
  std::vector<std::string> kernels;
  {
    const char* k_env = std::getenv("KERNELS");
    std::string list = k_env ? k_env : "dpu_gemv_fermat,dpu_gemv_fermat16";
    size_t pos = 0;
    while (pos <= list.size()) {
      const size_t comma = list.find(',', pos);
      kernels.push_back(list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  const char* d_env = std::getenv("DPUS");
  const uint32_t nr_dpus = d_env ? static_cast<uint32_t>(std::atoi(d_env)) : 0u;

  std::printf("%-6s %-10s %-22s %10s %10s %12s %12s %8s\n", "shape", "prime", "kernel",
              "load_ms", "mram_MiB", "kernel_ms", "answer_ms", "correct");
  int failures = 0;
  for (const Shape& shape : shapes)
  for (const uint32_t prime : primes) {
    kP = prime;
    const uint32_t m = shape.m;
    struct { uint32_t n, s, b; } prm{shape.n, shape.s, shape.n / shape.s};
    const uint64_t seed = 1234u + m + prime;
    emvp::Matrix mat(m, prm.n);
    FillField(mat.data.data(), mat.data.size(), seed);
    std::vector<uint32_t> query(prm.n);
    FillField(query.data(), query.size(), seed + 99u);

    std::vector<uint32_t> ref(static_cast<size_t>(prm.s) * m);
    BlockMatVecProduct(mat.data.data(), query.data(), ref.data(), m,
                             prm.n, prm.s, kP);
    std::printf("# %s: m=%u n=%u s=%u b=%u p=%u\n", shape.label.c_str(), m, prm.n,
                prm.s, prm.b, prime);

    for (const std::string& kernel : kernels) {
      const char* name = kernel.c_str();
      if (kernel == "cpu_fflas") {
        const bool f64 = FflasMatVecAvailable(prime) != 0;
        if (!f64 && !FflasMatVecAvailableI64(prime)) {
          std::printf("%-6s %-10u %-22s (no fflas for this prime / build)\n",
                      shape.label.c_str(), prime, name);
          continue;
        }
        const size_t total = static_cast<size_t>(m) * prm.n;
        std::unique_ptr<double[]> md;
        std::unique_ptr<int64_t[]> mi;
        const auto t0 = std::chrono::steady_clock::now();
        if (f64) {
          md.reset(new double[total]);
          ConvertBlockMatrixToF64(mat.data.data(), md.get(), m, prm.n, prm.s);
        } else {
          mi.reset(new int64_t[total]);
          ConvertBlockMatrixToI64(mat.data.data(), mi.get(), m, prm.n, prm.s);
        }
        const double load_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t0).count();
        std::vector<uint32_t> out(ref.size());
        auto answer = [&] {
          if (f64) BlockMatVecProductF64(md.get(), query.data(), out.data(), m, prm.n, prm.s, prime);
          else BlockMatVecProductI64(mi.get(), query.data(), out.data(), m, prm.n, prm.s, prime);
        };
        answer();  // untimed: checks the result
        const bool correct = out == ref;
        std::vector<double> answer_ms;
        for (int q = 0; q < queries; ++q) {
          const auto ta = std::chrono::steady_clock::now();
          answer();
          answer_ms.push_back(std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - ta).count());
        }
        std::printf("%-6s %-10u %-22s %10.0f %10s %12.2f %12.2f %8s  (%s)\n",
                    shape.label.c_str(), prime, name, load_ms, "-", Median(answer_ms),
                    Median(answer_ms), correct ? "yes" : "NO",
                    f64 ? "Modular<double>" : "Modular<int64_t>");
        std::fflush(stdout);
        if (csv) {
          std::fprintf(csv, "%s,%u,%u,%u,%u,%u,%s,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%s,%g,%u\n",
                       shape.label.c_str(), m, prm.n, prm.s, prm.b, prime, name, load_ms,
                       0.0, Mean(answer_ms), Median(answer_ms), Mean(answer_ms),
                       Median(answer_ms), queries, correct ? "yes" : "no", 8.0, 0u);
          std::fflush(csv);
        }
        if (!correct) failures++;
        if (const char* bl = std::getenv("BATCHES"); bl && f64) {
          // fgemm runs over ModularBalanced<double>: its own copy of the
          // matrix, converted once (the single-query copy md stays as is).
          std::unique_ptr<double[]> mb(new double[total]);
          ConvertBlockMatrixToF64Balanced(mat.data.data(), mb.get(), m, prm.n, prm.s, prime);
          for (const auto& tok : SplitCsv(bl)) {
            const uint32_t nb = static_cast<uint32_t>(std::atoi(tok.c_str()));
            if (nb == 0) continue;
            std::vector<uint32_t> qs(static_cast<size_t>(nb) * prm.n);
            FillField(qs.data(), qs.size(), seed + 1000u + nb);
            const size_t resp = static_cast<size_t>(prm.s) * m;
            std::vector<uint32_t> outs(static_cast<size_t>(nb) * resp);
            auto batch = [&] {
              BlockMatMatProductF64(mb.get(), qs.data(), outs.data(), m, prm.n, prm.s,
                                    prime, nb);
            };
            batch();  // untimed: checked per query against the single-query result
            bool ok = true;
            std::vector<uint32_t> one(resp);
            for (uint32_t q = 0; q < nb && ok; ++q) {
              BlockMatVecProductF64(md.get(), qs.data() + static_cast<size_t>(q) * prm.n,
                                    one.data(), m, prm.n, prm.s, prime);
              ok = std::equal(one.begin(), one.end(), outs.begin() + q * resp);
            }
            std::vector<double> pass_ms;
            for (int r = 0; r < std::max(3, queries / 2); ++r) {
              const auto ta = std::chrono::steady_clock::now();
              batch();
              pass_ms.push_back(std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - ta).count());
            }
            const std::string bname = "cpu_fflas_b" + std::to_string(nb);
            std::printf("%-6s %-10u %-22s %10s %10s %12.2f %12.2f %8s  (%.1f ms/query, %.1f queries/s)\n",
                        shape.label.c_str(), prime, bname.c_str(), "-", "-", Median(pass_ms),
                        Median(pass_ms), ok ? "yes" : "NO", Median(pass_ms) / nb,
                        1000.0 * nb / Median(pass_ms));
            std::fflush(stdout);
            if (csv) {
              std::fprintf(csv, "%s,%u,%u,%u,%u,%u,%s,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%s,%g,%u\n",
                           shape.label.c_str(), m, prm.n, prm.s, prm.b, prime, bname.c_str(),
                           0.0, 0.0, Mean(pass_ms), Median(pass_ms), Mean(pass_ms),
                           Median(pass_ms), static_cast<int>(pass_ms.size()),
                           ok ? "yes" : "no", 8.0, 0u);
              std::fflush(csv);
            }
            if (!ok) failures++;
          }
        }
        continue;
      }
      if (!Supports(kernel, prime)) {
        std::printf("%-6s %-10u %-22s (does not support this prime)\n",
                    shape.label.c_str(), prime, name);
        continue;
      }
      const std::string path = std::string(DPU_BINARY_DIR) + "/" + name + ".bin";
      emvp::PimContext ctx(nr_dpus, path.c_str());
      const auto t0 = std::chrono::steady_clock::now();
      ctx.LoadMatrix(mat, prm.s, kP);
      const double load_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
      const auto& first = ctx.AnswerView(query.data());
      const bool correct = first == ref;
      if (!correct) {  // where do results differ? (index = blk * m + row)
        size_t wrong = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
          if (first[i] != ref[i] && wrong++ < 5) {
            std::printf("  mismatch blk=%zu row=%zu got=%u want=%u\n", i / m,
                        i % m, first[i], ref[i]);
          }
        }
        std::printf("  %zu of %zu outputs differ\n", wrong, ref.size());
        const size_t rows_per_dpu = (m + ctx.NumDpus() - 1) / ctx.NumDpus();
        std::vector<size_t> per_dpu(ctx.NumDpus(), 0);
        for (size_t i = 0; i < ref.size(); ++i) {
          if (first[i] != ref[i]) per_dpu[(i % m) / rows_per_dpu]++;
        }
        for (size_t d = 0; d < per_dpu.size(); ++d) {
          if (per_dpu[d]) std::printf("  DPU %zu: %zu wrong outputs\n", d, per_dpu[d]);
        }
      }
      std::vector<double> kernel_ms, answer_ms;
      for (int q = 0; q < queries; ++q) {
        (void)ctx.AnswerView(query.data());
        const auto t = ctx.LastAnswerTiming();
        kernel_ms.push_back(t.kernel_ns / 1e6);
        answer_ms.push_back(t.total_ns / 1e6);
      }
      const double bytes_per_value =
          kernel.find("rns") != std::string::npos ? static_cast<double>(ctx.RnsModuli().size())  // residues
          : kernel.find("fermat16") != std::string::npos ? 2.0 : 4.0;  // fermat, p24: uint32
      const double mram_mib = static_cast<double>(m) * prm.n * bytes_per_value /
                              ctx.NumDpus() / (1024.0 * 1024.0);
      std::printf("%-6s %-10u %-22s %10.0f %10.1f %12.2f %12.2f %8s\n",
                  shape.label.c_str(), prime, name, load_ms, mram_mib,
                  Median(kernel_ms), Median(answer_ms), correct ? "yes" : "NO");
      std::fflush(stdout);
      if (csv) {
        std::fprintf(csv, "%s,%u,%u,%u,%u,%u,%s,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%s,%g,%u\n",
                     shape.label.c_str(), m, prm.n, prm.s, prm.b, prime, name, load_ms,
                     mram_mib, Mean(kernel_ms), Median(kernel_ms), Mean(answer_ms),
                     Median(answer_ms), queries, correct ? "yes" : "no", bytes_per_value,
                     ctx.NumDpus());
        std::fflush(csv);
      }
      if (!correct) failures++;

      // PIM_BATCHES=1,2,...: batched Answers (dpu_gemv_fermat16_batch), each
      // query checked against the CPU product; CSV kernel <kernel>_b<B>,
      // times per launch (kernel_ms = DPU kernel, answer_ms = whole Answer).
      const char* pb = std::getenv("PIM_BATCHES");
      if (pb && kernel.find("_batch") != std::string::npos) {
        for (const auto& tok : SplitCsv(pb)) {
          const uint32_t nb = static_cast<uint32_t>(std::atoi(tok.c_str()));
          if (nb == 0 || nb > emvp::PimContext::kMaxBatch) continue;
          const size_t qlen = static_cast<size_t>(prm.n);
          const size_t rlen = ref.size();
          std::vector<uint32_t> qs(nb * qlen);
          FillField(qs.data(), qs.size(), seed + 2000u + nb);
          const auto& outs = ctx.AnswerBatchView(qs.data(), nb);
          bool ok = outs.size() == nb * rlen;
          std::vector<uint32_t> one(rlen);
          for (uint32_t q = 0; q < nb && ok; ++q) {
            BlockMatVecProduct(mat.data.data(), qs.data() + q * qlen, one.data(), m,
                               prm.n, prm.s, kP);
            ok = std::equal(one.begin(), one.end(), outs.begin() + q * rlen);
          }
          std::vector<double> k_ms, a_ms;
          for (int r = 0; r < queries; ++r) {
            (void)ctx.AnswerBatchView(qs.data(), nb);
            const auto t = ctx.LastAnswerTiming();
            k_ms.push_back(t.kernel_ns / 1e6);
            a_ms.push_back(t.total_ns / 1e6);
          }
          const std::string bname = kernel + "_b" + std::to_string(nb);
          std::printf("%-6s %-10u %-22s %10s %10s %12.2f %12.2f %8s  (%.1f ms/query, %.1f queries/s)\n",
                      shape.label.c_str(), prime, bname.c_str(), "-", "-", Median(k_ms),
                      Median(a_ms), ok ? "yes" : "NO", Median(a_ms) / nb,
                      1000.0 * nb / Median(a_ms));
          std::fflush(stdout);
          if (csv) {
            std::fprintf(csv, "%s,%u,%u,%u,%u,%u,%s,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%s,%g,%u\n",
                         shape.label.c_str(), m, prm.n, prm.s, prm.b, prime, bname.c_str(),
                         0.0, 0.0, Mean(k_ms), Median(k_ms), Mean(a_ms), Median(a_ms),
                         queries, ok ? "yes" : "no", 2.0, ctx.NumDpus());
            std::fflush(csv);
          }
          if (!ok) failures++;
        }
      }
    }
  }
  if (csv) std::fclose(csv);
  return failures ? 1 : 0;
}
