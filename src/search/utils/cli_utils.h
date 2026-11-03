#pragma once

// Small command-line helpers shared by the search tools.

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace IMPRESS {

// Value following `key` (e.g. "--k 10"), or `def` when absent.
inline std::string GetArg(int argc, char** argv, const std::string& key,
                          const std::string& def) {
  for (int i = 1; i + 1 < argc; ++i)
    if (argv[i] == key) return argv[i + 1];
  return def;
}

inline bool HasFlag(int argc, char** argv, const std::string& key) {
  for (int i = 1; i < argc; ++i)
    if (argv[i] == key) return true;
  return false;
}

// Parse "1,2,4,8" -> sorted unique {1,2,4,8}; drops empty/non-positive
// entries and throws std::invalid_argument on non-numeric tokens.
inline std::vector<int> ParsePositiveInts(const std::string& raw) {
  std::vector<int> out;
  std::stringstream ss(raw);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (token.empty()) continue;
    const int value = std::stoi(token);
    if (value > 0) out.push_back(value);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

inline void ConfigureOpenMpThreads(int threads) {
  if (threads <= 0) {
    return;
  }
#ifdef _OPENMP
  omp_set_num_threads(threads);
  std::cout << "OpenMP threads: " << threads << "\n";
#else
  std::cout << "Ignoring --threads=" << threads
            << " because OpenMP is not enabled\n";
#endif
}

}  // namespace IMPRESS
