#include "search_utils.h"

#include <algorithm>
#include <cstddef>
#include <unordered_set>

namespace {

std::unordered_set<int> BuildTruthSet(const std::vector<int>& truth) {
  std::unordered_set<int> relevant;
  relevant.reserve(truth.size());
  for (int id : truth) {
    if (id >= 0) {
      relevant.insert(id);
    }
  }
  return relevant;
}

}  // namespace

double RecallAtK(const std::vector<int>& approx,
                 const std::vector<int>& truth,
                 int k) {
  if (truth.empty() || k <= 0) {
    return 0.0;
  }

  const auto relevant = BuildTruthSet(truth);
  if (relevant.empty()) {
    return 0.0;
  }

  int hits = 0;
  std::unordered_set<int> seen;
  seen.reserve(static_cast<size_t>(std::min(k, static_cast<int>(approx.size()))));
  for (int i = 0; i < std::min(k, static_cast<int>(approx.size())); ++i) {
    const int id = approx[static_cast<size_t>(i)];
    if (!seen.insert(id).second) {
      continue;
    }
    if (relevant.find(id) != relevant.end()) {
      hits++;
    }
  }

  const size_t denom = std::min(static_cast<size_t>(k), relevant.size());
  return static_cast<double>(hits) / static_cast<double>(denom);
}

double MRRAtK(const std::vector<int>& approx,
              const std::vector<int>& truth,
              int k) {
  if (truth.empty() || k <= 0) {
    return 0.0;
  }

  const auto relevant = BuildTruthSet(truth);
  if (relevant.empty()) {
    return 0.0;
  }

  for (int i = 0; i < std::min(k, static_cast<int>(approx.size())); ++i) {
    const int id = approx[static_cast<size_t>(i)];
    if (relevant.find(id) != relevant.end()) {
      return 1.0 / static_cast<double>(i + 1);
    }
  }
  return 0.0;
}
