// Quick batch timing test for the batched Fermat PIM kernel.
// Reports per-phase timing for AnswerBatch with varying batch sizes.
//
// Usage:
//   ./build/emvp/batch_timing_test --pim-binary ./build/dpu_gemv_batched_fermat.bin
//
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifdef ENABLE_PIM
#include "pim_accelerator.h"
#endif

#include "slsn_mvp.h"
#include "utils.h"

namespace {

struct Options {
  std::string pim_binary = "./dpu_gemv_batched_fermat.bin";
  std::string csv_out;
  uint32_t m = 1u << 13;
  uint32_t l = 1u << 13;
  uint32_t k = 16u;
  uint32_t s = 2u;
  uint32_t n_override = 0u;
  uint32_t max_batch = 16u;
  uint32_t query_offset = 0u;
  uint32_t pre_answerview = 0u;
  int64_t seed = 42;
};

bool ParsePositiveU32(const char* arg, uint32_t* value) {
  const unsigned long parsed = std::strtoul(arg, nullptr, 10);
  if (parsed == 0ul || parsed > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  *value = static_cast<uint32_t>(parsed);
  return true;
}

bool ParsePositiveI64(const char* arg, int64_t* value) {
  const long long parsed = std::strtoll(arg, nullptr, 10);
  if (parsed <= 0ll) {
    return false;
  }
  *value = static_cast<int64_t>(parsed);
  return true;
}

bool ParseOptions(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto require_value = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << flag << "\n";
        return nullptr;
      }
      return argv[++i];
    };

    if (arg == "--pim-binary") {
      const char* value = require_value("--pim-binary");
      if (value == nullptr) return false;
      options->pim_binary = value;
    } else if (arg == "--csv-out") {
      const char* value = require_value("--csv-out");
      if (value == nullptr) return false;
      options->csv_out = value;
    } else if (arg == "--m") {
      const char* value = require_value("--m");
      if (value == nullptr || !ParsePositiveU32(value, &options->m)) return false;
    } else if (arg == "--l") {
      const char* value = require_value("--l");
      if (value == nullptr || !ParsePositiveU32(value, &options->l)) return false;
    } else if (arg == "--k") {
      const char* value = require_value("--k");
      if (value == nullptr || !ParsePositiveU32(value, &options->k)) return false;
    } else if (arg == "--n") {
      const char* value = require_value("--n");
      if (value == nullptr || !ParsePositiveU32(value, &options->n_override)) return false;
    } else if (arg == "--s") {
      const char* value = require_value("--s");
      if (value == nullptr || !ParsePositiveU32(value, &options->s)) return false;
    } else if (arg == "--max-batch") {
      const char* value = require_value("--max-batch");
      if (value == nullptr || !ParsePositiveU32(value, &options->max_batch)) return false;
    } else if (arg == "--query-offset") {
      const char* value = require_value("--query-offset");
      if (value == nullptr) return false;
      const unsigned long parsed = std::strtoul(value, nullptr, 10);
      if (parsed > std::numeric_limits<uint32_t>::max()) return false;
      options->query_offset = static_cast<uint32_t>(parsed);
    } else if (arg == "--pre-answerview") {
      const char* value = require_value("--pre-answerview");
      if (value == nullptr || !ParsePositiveU32(value, &options->pre_answerview)) return false;
    } else if (arg == "--seed") {
      const char* value = require_value("--seed");
      if (value == nullptr || !ParsePositiveI64(value, &options->seed)) return false;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      return false;
    }
  }

  if (options->n_override != 0u) {
    if (options->n_override < options->l) {
      std::cerr << "--n must be >= --l\n";
      return false;
    }
    options->k = options->n_override - options->l;
  }
  const uint32_t n = options->l + options->k;
  if (options->s == 0u || (n % options->s) != 0u) {
    std::cerr << "Invalid dimensions: require (l + k) % s == 0\n";
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
#ifndef ENABLE_PIM
  std::cerr << "ENABLE_PIM not set\n";
  return 1;
#else
  Options options;
  if (!ParseOptions(argc, argv, &options)) {
    std::cerr << "Usage: " << argv[0]
              << " [--pim-binary PATH] [--csv-out PATH]"
                 " [--m M] [--l L] [--k K | --n N] [--s S]"
                 " [--max-batch N] [--query-offset N] [--pre-answerview N] [--seed N]\n";
    return 1;
  }

  constexpr uint32_t p = 65537;
  const int64_t seed = options.seed;
  const uint32_t m = options.m;
  const uint32_t l = options.l;
  const uint32_t k = options.k;
  const uint32_t s = options.s;
  const uint32_t n = l + k;
  const uint32_t b = n / s;

  emvp::SlsnParams params(p);
  params.m = m;
  params.l = l;
  params.k = k;
  params.n = n;
  params.s = s;
  params.b = b;

  std::cout << "Generating encoded matrix (m=" << m << " n=" << n
            << " l=" << l << " k=" << k << " s=" << s
            << " b=" << b << ")...\n";
  emvp::SlsnMVP slsn(params);
  emvp::SecretKey sk = slsn.KeyGen(seed);
  const std::vector<uint32_t> tdm = slsn.GenerateTDM(sk);
  const emvp::Matrix matrix = emvp::GeneratePrimeFieldMatrix(m, l, p, seed);
  const emvp::Matrix encoded = slsn.Encode(sk, matrix, tdm);

  std::cout << "Loading PIM binary: " << options.pim_binary << "\n";
  emvp::PimContext pim(0, options.pim_binary.c_str());
  pim.LoadMatrix(encoded, s, p);
  std::cout << "DPUs allocated: " << pim.NumDpus() << "\n";
  const std::vector<uint32_t> rns_moduli = pim.RnsModuli();
  if (!rns_moduli.empty()) {
    std::cout << "RNS moduli:";
    for (uint32_t mod : rns_moduli) {
      std::cout << ' ' << mod;
    }
    std::cout << "\n";
  }

  // Generate random queries
  const uint32_t max_batch = options.max_batch;
  const uint32_t total_queries =
      max_batch + options.query_offset + options.pre_answerview;
  std::vector<uint32_t> queries(static_cast<size_t>(total_queries) * n, 0u);
  for (size_t i = 0; i < queries.size(); ++i) {
    queries[i] = static_cast<uint32_t>(i * 7 + 13) % p;
  }
  const uint32_t* query_base =
      queries.data() + static_cast<size_t>(options.query_offset) * n;

  const uint32_t batch_sizes[] = {1, 2, 4, 8, 16};
  std::ofstream csv;
  if (!options.csv_out.empty()) {
    csv.open(options.csv_out, std::ios::out | std::ios::trunc);
    if (!csv.is_open()) {
      std::cerr << "Failed to open CSV output: " << options.csv_out << "\n";
      return 1;
    }
    csv << "binary,m,l,k,n,s,b,dpus,batch,total_ms,kernel_ms,h2d_ms,d2h_ms,pack_ms,reconstruct_ms,unpack_ms,kernel_query_ms\n";
  }

  // Warmup
  {
    std::vector<uint32_t> out(static_cast<size_t>(s) * m);
    for (uint32_t qi = 0; qi < options.pre_answerview; ++qi) {
      pim.AnswerView(query_base + static_cast<size_t>(qi) * n);
    }
    pim.AnswerBatch(query_base, 1, out.data());
  }

  std::cout << "\n--- Batch Timing Results ---\n";
  std::cout << "batch | total_ms | kernel_ms | h2d_ms | d2h_ms | "
               "pack_ms | reconstruct_ms | unpack_ms | kernel/query_ms\n";
  std::cout << "------+----------+-----------+--------+--------+"
               "---------+----------------+-----------+----------------\n";

  for (uint32_t bs : batch_sizes) {
    if (bs > max_batch) break;

      std::vector<uint32_t> out(static_cast<size_t>(bs) * s * m, 0u);

    // Run 3 iterations, take the median
    double times[3][8];
    for (int iter = 0; iter < 3; ++iter) {
      pim.AnswerBatch(query_base, bs, out.data());
      auto t = pim.LastAnswerTiming();
      times[iter][0] = static_cast<double>(t.total_ns) / 1e6;
      times[iter][1] = static_cast<double>(t.kernel_ns) / 1e6;
      times[iter][2] = static_cast<double>(t.h2d_query_ns) / 1e6;
      times[iter][3] = static_cast<double>(t.d2h_result_ns) / 1e6;
      times[iter][4] = static_cast<double>(t.pack_query_ns) / 1e6;
      times[iter][5] = static_cast<double>(t.result_reconstruct_ns) / 1e6;
      times[iter][6] = static_cast<double>(t.unpack_result_ns) / 1e6;
      times[iter][7] = times[iter][1] / bs;
    }

    // Use iteration 1 (middle) as representative (after warmup)
    int best = 1;
    if (times[2][0] < times[best][0]) best = 2;

    char buf[256];
    snprintf(buf, sizeof(buf),
             "%5u | %8.2f | %9.2f | %6.2f | %6.2f | %7.2f | %14.2f | %9.2f | %15.2f",
             bs, times[best][0], times[best][1], times[best][2],
             times[best][3], times[best][4], times[best][5], times[best][6],
             times[best][7]);
    std::cout << buf << "\n";

    if (csv.is_open()) {
      csv << options.pim_binary << ','
          << m << ','
          << l << ','
          << k << ','
          << n << ','
          << s << ','
          << b << ','
          << pim.NumDpus() << ','
          << bs << ','
          << times[best][0] << ','
          << times[best][1] << ','
          << times[best][2] << ','
          << times[best][3] << ','
          << times[best][4] << ','
          << times[best][5] << ','
          << times[best][6] << ','
          << times[best][7] << '\n';
    }
  }

  return 0;
#endif
}
