#pragma once

#include <algorithm>
#include <cstddef>
#include <immintrin.h>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

inline float ComputeL2Sqr(const float* a, const float* b, int d) {
#if defined(__AVX__)
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= d; i += 8) {
    const __m256 av = _mm256_loadu_ps(a + i);
    const __m256 bv = _mm256_loadu_ps(b + i);
    const __m256 diff = _mm256_sub_ps(av, bv);
#if defined(__FMA__)
    acc = _mm256_fmadd_ps(diff, diff, acc);
#else
    acc = _mm256_add_ps(acc, _mm256_mul_ps(diff, diff));
#endif
  }

  __m128 low = _mm256_castps256_ps128(acc);
  __m128 high = _mm256_extractf128_ps(acc, 1);
  __m128 sum128 = _mm_add_ps(low, high);
  sum128 = _mm_hadd_ps(sum128, sum128);
  sum128 = _mm_hadd_ps(sum128, sum128);
  float sum = _mm_cvtss_f32(sum128);
  for (; i < d; ++i) {
    const float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
#else
  float sum = 0.0f;
  for (int i = 0; i < d; ++i) {
    const float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
#endif
}

inline float ComputeInnerProduct(const float* a, const float* b, int d) {
#if defined(__AVX__)
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= d; i += 8) {
    const __m256 av = _mm256_loadu_ps(a + i);
    const __m256 bv = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
    acc = _mm256_fmadd_ps(av, bv, acc);
#else
    acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
#endif
  }

  __m128 low = _mm256_castps256_ps128(acc);
  __m128 high = _mm256_extractf128_ps(acc, 1);
  __m128 sum128 = _mm_add_ps(low, high);
  sum128 = _mm_hadd_ps(sum128, sum128);
  sum128 = _mm_hadd_ps(sum128, sum128);
  float sum = _mm_cvtss_f32(sum128);
  for (; i < d; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
#else
  float sum = 0.0f;
  for (int i = 0; i < d; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
#endif
}

enum class ScoreOrder {
  LowerIsBetter,
  HigherIsBetter,
};

template <typename IdT, typename ScoreT>
std::vector<int> TopKIdsByScore(const std::vector<IdT>& ids,
                                const std::vector<ScoreT>& scores,
                                int k,
                                ScoreOrder order) {
  if (ids.size() != scores.size()) {
    throw std::invalid_argument("ids and scores sizes must match");
  }

  const int k_use = std::min(k, static_cast<int>(ids.size()));
  if (k_use <= 0) {
    return {};
  }

  auto better = [order](const auto& lhs, const auto& rhs) {
    if (order == ScoreOrder::HigherIsBetter) {
      return lhs.first > rhs.first;
    }
    return lhs.first < rhs.first;
  };

  if (k_use <= 64 && k_use < static_cast<int>(ids.size())) {
    std::vector<std::pair<ScoreT, int>> top;
    top.reserve(static_cast<size_t>(k_use));
    for (size_t i = 0; i < ids.size(); ++i) {
      std::pair<ScoreT, int> item(scores[i], static_cast<int>(ids[i]));
      if (static_cast<int>(top.size()) == k_use && !better(item, top.back())) {
        continue;
      }
      auto pos = std::lower_bound(top.begin(), top.end(), item, better);
      top.insert(pos, item);
      if (static_cast<int>(top.size()) > k_use) {
        top.pop_back();
      }
    }

    std::vector<int> top_ids;
    top_ids.reserve(static_cast<size_t>(k_use));
    for (const auto& item : top) {
      top_ids.push_back(item.second);
    }
    return top_ids;
  }

  std::vector<std::pair<ScoreT, int>> ranked;
  ranked.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    ranked.emplace_back(scores[i], static_cast<int>(ids[i]));
  }

  if (k_use < static_cast<int>(ranked.size())) {
    auto nth = ranked.begin() + k_use;
    std::nth_element(ranked.begin(), nth, ranked.end(), better);
    std::sort(ranked.begin(), nth, better);
  } else {
    std::sort(ranked.begin(), ranked.end(), better);
  }

  std::vector<int> top_ids;
  top_ids.reserve(static_cast<size_t>(k_use));
  for (int i = 0; i < k_use; ++i) {
    top_ids.push_back(ranked[static_cast<size_t>(i)].second);
  }
  return top_ids;
}

// Top-k distinct ids, each id ranked by its best score; equal scores rank the
// smaller id first, so the result does not depend on the candidate order.
// Large inputs are scanned in parallel blocks and the block results merged:
// exact, since an id in the overall top-k is in the top-k of the block holding
// its best score.
template <typename IdT, typename ScoreT>
std::vector<int> TopKUniqueIdsByScore(const std::vector<IdT>& ids,
                                      const std::vector<ScoreT>& scores,
                                      int k,
                                      ScoreOrder order) {
  if (ids.size() != scores.size()) {
    throw std::invalid_argument("ids and scores sizes must match");
  }
  const size_t n = ids.size();
  const int k_use = static_cast<int>(std::min<size_t>(k > 0 ? k : 0, n));
  if (k_use <= 0) {
    return {};
  }

  using Item = std::pair<ScoreT, int>;
  auto better = [order](const Item& lhs, const Item& rhs) {
    if (lhs.first != rhs.first) {
      return order == ScoreOrder::HigherIsBetter ? lhs.first > rhs.first
                                                 : lhs.first < rhs.first;
    }
    return lhs.second < rhs.second;
  };

  std::vector<Item> top;
  if (k_use > 256) {  // large k: deduplicate by sorting, then select
    std::vector<Item> items(n);
    for (size_t i = 0; i < n; ++i) {
      items[i] = Item(scores[i], static_cast<int>(ids[i]));
    }
    std::sort(items.begin(), items.end(), [&](const Item& a, const Item& b) {
      return a.second != b.second ? a.second < b.second : better(a, b);
    });
    items.erase(std::unique(items.begin(), items.end(),
                            [](const Item& a, const Item& b) { return a.second == b.second; }),
                items.end());
    const size_t keep = std::min<size_t>(k_use, items.size());
    std::partial_sort(items.begin(), items.begin() + keep, items.end(), better);
    items.resize(keep);
    top = std::move(items);
  } else {
    // `list` stays sorted best first, with distinct ids and at most k_use items.
    auto offer = [&](std::vector<Item>& list, const Item& item) {
      if (static_cast<int>(list.size()) == k_use && !better(item, list.back())) {
        return;
      }
      for (auto it = list.begin(); it != list.end(); ++it) {
        if (it->second == item.second) {
          if (!better(item, *it)) return;
          list.erase(it);
          break;
        }
      }
      list.insert(std::lower_bound(list.begin(), list.end(), item, better), item);
      if (static_cast<int>(list.size()) > k_use) list.pop_back();
    };
    top.reserve(static_cast<size_t>(k_use) + 1);
    bool done = false;
#if defined(_OPENMP)
    if (n >= (size_t{1} << 16) && omp_get_max_threads() > 1 && !omp_in_parallel()) {
      std::vector<std::vector<Item>> part(static_cast<size_t>(omp_get_max_threads()));
#pragma omp parallel
      {
        const size_t t = static_cast<size_t>(omp_get_thread_num());
        const size_t nt = static_cast<size_t>(omp_get_num_threads());
        auto& mine = part[t];
        mine.reserve(static_cast<size_t>(k_use) + 1);
        for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) {
          offer(mine, Item(scores[i], static_cast<int>(ids[i])));
        }
      }
      for (const auto& p : part) {
        for (const auto& item : p) offer(top, item);
      }
      done = true;
    }
#endif
    if (!done) {
      for (size_t i = 0; i < n; ++i) {
        offer(top, Item(scores[i], static_cast<int>(ids[i])));
      }
    }
  }

  std::vector<int> top_ids;
  top_ids.reserve(top.size());
  for (const auto& item : top) top_ids.push_back(item.second);
  return top_ids;
}

double RecallAtK(const std::vector<int>& approx,
                 const std::vector<int>& truth,
                 int k);
double MRRAtK(const std::vector<int>& approx,
              const std::vector<int>& truth,
              int k);
