#pragma once

#include <algorithm>
#include <cstddef>
#include <immintrin.h>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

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

template <typename IdT, typename ScoreT>
std::vector<int> TopKUniqueIdsByScore(const std::vector<IdT>& ids,
                                      const std::vector<ScoreT>& scores,
                                      int k,
                                      ScoreOrder order) {
  if (ids.size() != scores.size()) {
    throw std::invalid_argument("ids and scores sizes must match");
  }

  std::vector<int> direct_top = TopKIdsByScore(ids, scores, k, order);
  if (direct_top.size() <= 1) {
    return direct_top;
  }
  std::vector<int> sorted_top = direct_top;
  std::sort(sorted_top.begin(), sorted_top.end());
  if (std::adjacent_find(sorted_top.begin(), sorted_top.end()) ==
      sorted_top.end()) {
    return direct_top;
  }

  std::unordered_map<int, size_t> offset_by_id;
  offset_by_id.reserve(ids.size());
  std::vector<int> unique_ids;
  std::vector<ScoreT> unique_scores;
  unique_ids.reserve(ids.size());
  unique_scores.reserve(ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    const int id = static_cast<int>(ids[i]);
    auto it = offset_by_id.find(id);
    if (it == offset_by_id.end()) {
      offset_by_id.emplace(id, unique_ids.size());
      unique_ids.push_back(id);
      unique_scores.push_back(scores[i]);
      continue;
    }

    ScoreT& best = unique_scores[it->second];
    if ((order == ScoreOrder::HigherIsBetter && scores[i] > best) ||
        (order == ScoreOrder::LowerIsBetter && scores[i] < best)) {
      best = scores[i];
    }
  }

  return TopKIdsByScore(unique_ids, unique_scores, k, order);
}

double RecallAtK(const std::vector<int>& approx,
                 const std::vector<int>& truth,
                 int k);
double MRRAtK(const std::vector<int>& approx,
              const std::vector<int>& truth,
              int k);
