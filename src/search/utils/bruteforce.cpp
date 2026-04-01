#include "bruteforce.h"

#include <algorithm>
#include <immintrin.h>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

float L2Sqr(const float *a, const float *b, int d) {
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
  float s = _mm_cvtss_f32(sum128);
  for (; i < d; ++i) {
    const float t = a[i] - b[i];
    s += t * t;
  }
  return s;
#else
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    const float t = a[i] - b[i];
    s += t * t;
  }
  return s;
#endif
}

float Dot(const float *a, const float *b, int d) {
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
  float s = _mm_cvtss_f32(sum128);
  for (; i < d; ++i) {
    s += a[i] * b[i];
  }
  return s;
#else
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    s += a[i] * b[i];
  }
  return s;
#endif
}

struct HeapItem {
  float dist;
  int id;
};

struct MaxHeap {
  int k = 0;
  std::vector<HeapItem> a;
};

bool HeapLess(const HeapItem &x, const HeapItem &y) { return x.dist < y.dist; }

void HeapSiftUp(MaxHeap &h, int i) {
  while (i > 0) {
    int p = (i - 1) / 2;
    if (!HeapLess(h.a[p], h.a[i])) {
      break;
    }
    std::swap(h.a[p], h.a[i]);
    i = p;
  }
}

void HeapSiftDown(MaxHeap &h, int i) {
  for (;;) {
    int l = 2 * i + 1;
    int r = l + 1;
    int m = i;
    if (l < static_cast<int>(h.a.size()) && HeapLess(h.a[m], h.a[l])) {
      m = l;
    }
    if (r < static_cast<int>(h.a.size()) && HeapLess(h.a[m], h.a[r])) {
      m = r;
    }
    if (m == i) {
      break;
    }
    std::swap(h.a[m], h.a[i]);
    i = m;
  }
}

void HeapPush(MaxHeap &h, float dist, int id) {
  if (static_cast<int>(h.a.size()) < h.k) {
    h.a.push_back({dist, id});
    HeapSiftUp(h, static_cast<int>(h.a.size()) - 1);
  } else if (dist < h.a[0].dist) {
    h.a[0] = {dist, id};
    HeapSiftDown(h, 0);
  }
}

}  // namespace

std::vector<int> BruteForceTopK(const std::vector<float> &data,
                                int n_samples,
                                int dimension,
                                const float *query,
                                int k,
                                const std::string &metric) {
  if (k <= 0 || n_samples <= 0) {
    return {};
  }

  const bool use_l2 = (metric == "l2");

#if defined(_OPENMP)
  const int num_threads = omp_get_max_threads();
  std::vector<MaxHeap> local_heaps(static_cast<size_t>(num_threads));
  for (auto &heap : local_heaps) {
    heap.k = k;
    heap.a.reserve(static_cast<size_t>(k));
  }

#pragma omp parallel
  {
    int tid = omp_get_thread_num();
    MaxHeap &heap = local_heaps[static_cast<size_t>(tid)];

#pragma omp for schedule(static)
    for (int i = 0; i < n_samples; ++i) {
      const float *vi = data.data() + static_cast<size_t>(i) * dimension;
      const float dist = use_l2 ? L2Sqr(vi, query, dimension)
                                : -Dot(vi, query, dimension);
      HeapPush(heap, dist, i);
    }
  }

  MaxHeap heap;
  heap.k = k;
  heap.a.reserve(static_cast<size_t>(k));
  for (const auto &local : local_heaps) {
    for (const auto &item : local.a) {
      HeapPush(heap, item.dist, item.id);
    }
  }
#else
  MaxHeap heap;
  heap.k = k;
  heap.a.reserve(static_cast<size_t>(k));

  for (int i = 0; i < n_samples; ++i) {
    const float *vi = data.data() + static_cast<size_t>(i) * dimension;
    const float dist = use_l2 ? L2Sqr(vi, query, dimension)
                              : -Dot(vi, query, dimension);
    HeapPush(heap, dist, i);
  }
#endif

  std::sort(heap.a.begin(), heap.a.end(),
            [](const auto &a, const auto &b) { return a.dist < b.dist; });

  std::vector<int> ids;
  ids.reserve(heap.a.size());
  for (const auto &item : heap.a) {
    ids.push_back(item.id);
  }
  return ids;
}
