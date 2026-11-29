#include "mvp/matrix.h"
#include "mvp/mvp.h"
#include "pim_host.h"
#include "utils/utils.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

uint32_t kP = 65537u;
constexpr uint32_t kL = 16384u;

uint64_t SplitMix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

void FillField(uint32_t *data, size_t n, uint64_t seed) {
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

double Mean(const std::vector<double> &v) {
  double sum = 0.0;
  for (double x : v)
    sum += x;
  return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
}

std::vector<std::string> SplitCsv(const std::string &list) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos <= list.size()) {
    const size_t comma = list.find(',', pos);
    std::string item = list.substr(
        pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!item.empty())
      out.push_back(item);
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return out;
}

bool Supports(const std::string &kernel, uint32_t p) {
  if (kernel.find("fermat") != std::string::npos)
    return p == 65537u;
  if (kernel.find("p24") != std::string::npos)
    return p <= (1u << 24);
  return true;
}

struct Shape {
  std::string label;
  uint32_t m, n, s;
};

}

int main(int argc, char **argv) {
  std::vector<int> gibs;
  for (int i = 1; i < argc; ++i)
    gibs.push_back(std::atoi(argv[i]));
  if (gibs.empty())
    gibs = {1, 5, 10};
  if (const char *p_env = std::getenv("PRIME"))
    kP = static_cast<uint32_t>(std::atoll(p_env));
  std::vector<uint32_t> primes{kP};
  if (const char *ps = std::getenv("PRIMES")) {
    primes.clear();
    for (const auto &t : SplitCsv(ps))
      primes.push_back(static_cast<uint32_t>(std::atoll(t.c_str())));
  }
  std::vector<Shape> shapes;
  if (const char *sh = std::getenv("SHAPE")) {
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
  FILE *csv = nullptr;
  if (const char *c = std::getenv("CSV")) {
    csv = std::fopen(c, "a");
    if (csv && std::ftell(csv) == 0) {
      std::fprintf(
          csv,
          "shape,m,n,s,b,prime,kernel,load_ms,mram_mib,kernel_ms_mean,"
          "kernel_ms_median,answer_ms_mean,answer_ms_median,queries,correct,"
          "bytes_per_elem,dpus\n");
    }
  }
  const char *q_env = std::getenv("QUERIES");
  const int queries = q_env ? std::max(1, std::atoi(q_env)) : 20;
  std::vector<std::string> kernels;
  {
    const char *k_env = std::getenv("KERNELS");
    std::string list =
        k_env ? k_env : "dpu_gemv,dpu_gemv_fermat16,dpu_gemv_p24,dpu_gemv_rns";
    size_t pos = 0;
    while (pos <= list.size()) {
      const size_t comma = list.find(',', pos);
      kernels.push_back(list.substr(
          pos, comma == std::string::npos ? std::string::npos : comma - pos));
      if (comma == std::string::npos)
        break;
      pos = comma + 1;
    }
  }
  const char *d_env = std::getenv("DPUS");
  const uint32_t nr_dpus = d_env ? static_cast<uint32_t>(std::atoi(d_env)) : 0u;

  std::printf("%-6s %-10s %-22s %10s %10s %12s %12s %8s\n", "shape", "prime",
              "kernel", "load_ms", "mram_MiB", "kernel_ms", "answer_ms",
              "correct");
  int failures = 0;
  for (const Shape &shape : shapes)
    for (const uint32_t prime : primes) {
      kP = prime;
      const uint32_t m = shape.m;
      struct {
        uint32_t n, s, b;
      } prm{shape.n, shape.s, shape.n / shape.s};
      const uint64_t seed = 1234u + m + prime;
      emvp::Matrix mat(m, prm.n);
      FillField(mat.data.data(), mat.data.size(), seed);
      std::vector<uint32_t> query(prm.n);
      FillField(query.data(), query.size(), seed + 99u);

      std::vector<uint32_t> ref(static_cast<size_t>(prm.s) * m);
      BlockMatVecProduct(mat.data.data(), query.data(), ref.data(), m, prm.n,
                         prm.s, kP);
      std::printf("# %s: m=%u n=%u s=%u b=%u p=%u\n", shape.label.c_str(), m,
                  prm.n, prm.s, prm.b, prime);

      for (const std::string &kernel : kernels) {
        const char *name = kernel.c_str();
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
                                     std::chrono::steady_clock::now() - t0)
                                     .count();
          std::vector<uint32_t> out(ref.size());
          auto answer = [&] {
            if (f64)
              BlockMatVecProductF64(md.get(), query.data(), out.data(), m,
                                    prm.n, prm.s, prime);
            else
              BlockMatVecProductI64(mi.get(), query.data(), out.data(), m,
                                    prm.n, prm.s, prime);
          };
          answer();
          const bool correct = out == ref;
          std::vector<double> answer_ms;
          for (int q = 0; q < queries; ++q) {
            const auto ta = std::chrono::steady_clock::now();
            answer();
            answer_ms.push_back(std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - ta)
                                    .count());
          }
          std::printf("%-6s %-10u %-22s %10.0f %10s %12.2f %12.2f %8s  (%s)\n",
                      shape.label.c_str(), prime, name, load_ms, "-",
                      Median(answer_ms), Median(answer_ms),
                      correct ? "yes" : "NO",
                      f64 ? "Modular<double>" : "Modular<int64_t>");
          std::fflush(stdout);
          if (csv) {
            std::fprintf(csv,
                         "%s,%u,%u,%u,%u,%u,%s,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%"
                         "d,%s,%g,%u\n",
                         shape.label.c_str(), m, prm.n, prm.s, prm.b, prime,
                         name, load_ms, 0.0, Mean(answer_ms), Median(answer_ms),
                         Mean(answer_ms), Median(answer_ms), queries,
                         correct ? "yes" : "no", 8.0, 0u);
            std::fflush(csv);
          }
          if (!correct)
            failures++;
          continue;
        }
        if (!Supports(kernel, prime)) {
          std::printf("%-6s %-10u %-22s (does not support this prime)\n",
                      shape.label.c_str(), prime, name);
          continue;
        }
        const std::string path =
            std::string(DPU_BINARY_DIR) + "/" + name + ".bin";
        emvp::PimContext ctx(nr_dpus, path.c_str());
        const auto t0 = std::chrono::steady_clock::now();
        ctx.LoadMatrix(mat, prm.s, kP);
        const double load_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count();
        const auto &first = ctx.AnswerView(query.data());
        const bool correct = first == ref;
        if (!correct) {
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
            if (first[i] != ref[i])
              per_dpu[(i % m) / rows_per_dpu]++;
          }
          for (size_t d = 0; d < per_dpu.size(); ++d) {
            if (per_dpu[d])
              std::printf("  DPU %zu: %zu wrong outputs\n", d, per_dpu[d]);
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
            kernel.find("rns") != std::string::npos
                ? static_cast<double>(ctx.RnsModuli().size())
            : kernel.find("fermat16") != std::string::npos
                ? 2.0
                : 4.0;
        const double mram_mib = static_cast<double>(m) * prm.n *
                                bytes_per_value / ctx.NumDpus() /
                                (1024.0 * 1024.0);
        std::printf("%-6s %-10u %-22s %10.0f %10.1f %12.2f %12.2f %8s\n",
                    shape.label.c_str(), prime, name, load_ms, mram_mib,
                    Median(kernel_ms), Median(answer_ms),
                    correct ? "yes" : "NO");
        std::fflush(stdout);
        if (csv) {
          std::fprintf(csv,
                       "%s,%u,%u,%u,%u,%u,%s,%.1f,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%"
                       "s,%g,%u\n",
                       shape.label.c_str(), m, prm.n, prm.s, prm.b, prime, name,
                       load_ms, mram_mib, Mean(kernel_ms), Median(kernel_ms),
                       Mean(answer_ms), Median(answer_ms), queries,
                       correct ? "yes" : "no", bytes_per_value, ctx.NumDpus());
          std::fflush(csv);
        }
        if (!correct)
          failures++;
      }
    }
  if (csv)
    std::fclose(csv);
  return failures ? 1 : 0;
}
