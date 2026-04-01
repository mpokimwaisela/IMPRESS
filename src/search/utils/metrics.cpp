#include "metrics.h"

#include <algorithm>

double RecallAtK(const std::vector<int> &approx, const std::vector<int> &truth, int k) {
  if (truth.empty() || k <= 0) {
    return 0.0;
  }
  int k_use = std::min(k, static_cast<int>(truth.size()));
  int hits = 0;
  for (int i = 0; i < std::min(k, static_cast<int>(approx.size())); ++i) {
    int id = approx[static_cast<size_t>(i)];
    for (int j = 0; j < k_use; ++j) {
      if (id == truth[static_cast<size_t>(j)]) {
        hits++;
        break;
      }
    }
  }
  return static_cast<double>(hits) / static_cast<double>(k_use);
}
