#include "bruteforce.h"

#include <algorithm>
#include <vector>

namespace {

float L2Sqr(const float *a, const float *b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    float t = a[i] - b[i];
    s += t * t;
  }
  return s;
}

float Dot(const float *a, const float *b, int d) {
  float s = 0.0f;
  for (int i = 0; i < d; ++i) {
    s += a[i] * b[i];
  }
  return s;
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
  MaxHeap heap;
  heap.k = k;
  heap.a.reserve(static_cast<size_t>(k));

  for (int i = 0; i < n_samples; ++i) {
    const float *vi = data.data() + static_cast<size_t>(i) * dimension;
    float dist = 0.0f;
    if (metric == "l2") {
      dist = L2Sqr(vi, query, dimension);
    } else {
      dist = -Dot(vi, query, dimension);
    }
    HeapPush(heap, dist, i);
  }

  std::sort(heap.a.begin(), heap.a.end(),
            [](const auto &a, const auto &b) { return a.dist < b.dist; });

  std::vector<int> ids;
  ids.reserve(heap.a.size());
  for (const auto &item : heap.a) {
    ids.push_back(item.id);
  }
  return ids;
}
