#include "hnsw_index.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

HNSWIndex::HNSWIndex(int dimension,
                     int m,
                     int ef_construction,
                     std::string metric,
                     unsigned int seed)
    : dimension_(dimension),
      m_(std::max(2, m)),
      max_m0_(std::max(4, 2 * m_)),
      ef_construction_(std::max(4, ef_construction)),
      metric_(std::move(metric)),
      enterpoint_(-1),
      max_level_(-1),
      unif_(0.0f, 1.0f),
      rng_(seed) {
  if (dimension_ <= 0) {
    throw std::invalid_argument("dimension must be > 0");
  }
  if (metric_ != "l2" && metric_ != "ip") {
    throw std::invalid_argument("metric must be 'l2' or 'ip'");
  }
}

float HNSWIndex::Distance(const float *a, const float *b) const {
  if (metric_ == "l2") {
    float s = 0.0f;
    for (int i = 0; i < dimension_; ++i) {
      float d = a[i] - b[i];
      s += d * d;
    }
    return s;
  }

  float dot = 0.0f;
  for (int i = 0; i < dimension_; ++i) {
    dot += a[i] * b[i];
  }
  return -dot;
}

float HNSWIndex::DistanceToNode(const float *query, int node_index) const {
  const float *base = data_.data() + static_cast<size_t>(node_index) * dimension_;
  return Distance(query, base);
}

float HNSWIndex::DistanceBetweenNodes(int a, int b) const {
  const float *va = data_.data() + static_cast<size_t>(a) * dimension_;
  const float *vb = data_.data() + static_cast<size_t>(b) * dimension_;
  return Distance(va, vb);
}

int HNSWIndex::SampleLevel() {
  int level = 0;
  const float p = 1.0f / static_cast<float>(m_);
  while (level < 32 && unif_(rng_) < p) {
    ++level;
  }
  return level;
}

int HNSWIndex::GreedySearchLevel(const float *query, int entry, int layer) const {
  int curr = entry;
  float curr_dist = DistanceToNode(query, curr);

  bool changed = true;
  while (changed) {
    changed = false;
    const auto &neighbors = nodes_[static_cast<size_t>(curr)].neighbors[static_cast<size_t>(layer)];
    for (int nb : neighbors) {
      float d = DistanceToNode(query, nb);
      if (d < curr_dist) {
        curr_dist = d;
        curr = nb;
        changed = true;
      }
    }
  }
  return curr;
}

std::vector<HNSWIndex::DistNode> HNSWIndex::SearchLayer(const float *query,
                                                        const std::vector<int> &entry_points,
                                                        int ef,
                                                        int layer) const {
  std::priority_queue<DistNode, std::vector<DistNode>, CandidateMinCmp> candidates;
  std::priority_queue<DistNode, std::vector<DistNode>, TopMaxCmp> top;
  std::unordered_set<int> visited;
  visited.reserve(static_cast<size_t>(ef) * 8);

  for (int ep : entry_points) {
    if (ep < 0) {
      continue;
    }
    float d = DistanceToNode(query, ep);
    DistNode dn{d, ep};
    candidates.push(dn);
    top.push(dn);
    visited.insert(ep);
  }

  while (!candidates.empty()) {
    DistNode curr = candidates.top();
    if (!top.empty() && static_cast<int>(top.size()) >= ef && curr.dist > top.top().dist) {
      break;
    }
    candidates.pop();

    const auto &neighbors = nodes_[static_cast<size_t>(curr.index)].neighbors[static_cast<size_t>(layer)];
    for (int nb : neighbors) {
      if (!visited.insert(nb).second) {
        continue;
      }
      float d = DistanceToNode(query, nb);
      if (static_cast<int>(top.size()) < ef || d < top.top().dist) {
        DistNode dn{d, nb};
        candidates.push(dn);
        top.push(dn);
        if (static_cast<int>(top.size()) > ef) {
          top.pop();
        }
      }
    }
  }

  std::vector<DistNode> result;
  result.reserve(top.size());
  while (!top.empty()) {
    result.push_back(top.top());
    top.pop();
  }
  std::sort(result.begin(), result.end(), [](const DistNode &a, const DistNode &b) {
    return a.dist < b.dist;
  });
  return result;
}

std::vector<int> HNSWIndex::SelectNeighborsHeuristic(const std::vector<DistNode> &candidates,
                                                     int query_node_index,
                                                     int max_neighbors,
                                                     bool keep_pruned) const {
  if (max_neighbors <= 0) {
    return {};
  }

  std::unordered_map<int, float> best_dist;
  best_dist.reserve(candidates.size());
  for (const auto &c : candidates) {
    if (c.index < 0 || c.index == query_node_index) {
      continue;
    }
    auto it = best_dist.find(c.index);
    if (it == best_dist.end() || c.dist < it->second) {
      best_dist[c.index] = c.dist;
    }
  }

  std::vector<DistNode> sorted;
  sorted.reserve(best_dist.size());
  for (const auto &kv : best_dist) {
    sorted.push_back({kv.second, kv.first});
  }
  std::sort(sorted.begin(), sorted.end(), [](const DistNode &a, const DistNode &b) {
    return a.dist < b.dist;
  });

  std::vector<int> selected;
  selected.reserve(static_cast<size_t>(max_neighbors));
  std::vector<int> pruned;
  pruned.reserve(sorted.size());

  for (const auto &cand : sorted) {
    bool good = true;
    for (int chosen : selected) {
      if (DistanceBetweenNodes(cand.index, chosen) < cand.dist) {
        good = false;
        break;
      }
    }
    if (good) {
      selected.push_back(cand.index);
      if (static_cast<int>(selected.size()) >= max_neighbors) {
        break;
      }
    } else if (keep_pruned) {
      pruned.push_back(cand.index);
    }
  }

  if (keep_pruned && static_cast<int>(selected.size()) < max_neighbors) {
    for (int x : pruned) {
      selected.push_back(x);
      if (static_cast<int>(selected.size()) >= max_neighbors) {
        break;
      }
    }
  }

  return selected;
}

void HNSWIndex::PruneNodeNeighbors(int node_index, int layer, int max_neighbors) {
  auto &nb = nodes_[static_cast<size_t>(node_index)].neighbors[static_cast<size_t>(layer)];
  if (static_cast<int>(nb.size()) <= max_neighbors) {
    return;
  }

  std::vector<DistNode> scored;
  scored.reserve(nb.size());
  for (int x : nb) {
    scored.push_back({DistanceBetweenNodes(node_index, x), x});
  }
  nb = SelectNeighborsHeuristic(scored, node_index, max_neighbors, true);
}

void HNSWIndex::AddPoint(const float *vec, int id) {
  const int level = SampleLevel();
  const int new_index = static_cast<int>(nodes_.size());

  nodes_.push_back(Node{});
  Node &node = nodes_.back();
  node.id = id;
  node.level = level;
  node.neighbors.resize(static_cast<size_t>(level + 1));

  if (enterpoint_ < 0) {
    enterpoint_ = new_index;
    max_level_ = level;
    return;
  }

  int curr = enterpoint_;
  for (int l = max_level_; l > level; --l) {
    curr = GreedySearchLevel(vec, curr, l);
  }

  for (int l = std::min(level, max_level_); l >= 0; --l) {
    const int ef = std::max(ef_construction_, m_);
    std::vector<DistNode> candidates = SearchLayer(vec, {curr}, ef, l);
    int max_neighbors = (l == 0) ? max_m0_ : m_;
    std::vector<int> selected = SelectNeighborsHeuristic(candidates, new_index, max_neighbors, true);

    node.neighbors[static_cast<size_t>(l)] = selected;
    for (int nb : selected) {
      auto &other_layer = nodes_[static_cast<size_t>(nb)].neighbors[static_cast<size_t>(l)];
      if (std::find(other_layer.begin(), other_layer.end(), new_index) == other_layer.end()) {
        other_layer.push_back(new_index);
      }
      PruneNodeNeighbors(nb, l, max_neighbors);
    }

    if (!candidates.empty()) {
      curr = candidates.front().index;
    }
  }

  if (level > max_level_) {
    enterpoint_ = new_index;
    max_level_ = level;
  }
}

void HNSWIndex::Add(const std::vector<float> &vectors,
                    int n_vectors,
                    const std::vector<int> *ids) {
  if (n_vectors < 0) {
    throw std::invalid_argument("n_vectors must be >= 0");
  }
  if (static_cast<size_t>(n_vectors) * static_cast<size_t>(dimension_) > vectors.size()) {
    throw std::invalid_argument("vectors size is smaller than n_vectors * dimension");
  }
  if (ids && static_cast<int>(ids->size()) < n_vectors) {
    throw std::invalid_argument("ids size is smaller than n_vectors");
  }

  const size_t offset = data_.size();
  data_.insert(data_.end(), vectors.begin(), vectors.begin() + static_cast<ptrdiff_t>(n_vectors) * dimension_);
  (void)offset;

  for (int i = 0; i < n_vectors; ++i) {
    const float *vec = data_.data() + static_cast<size_t>(nodes_.size()) * dimension_;
    int id = ids ? (*ids)[static_cast<size_t>(i)] : static_cast<int>(nodes_.size());
    AddPoint(vec, id);
  }
}

std::pair<std::vector<float>, std::vector<int>> HNSWIndex::Search(const std::vector<float> &query,
                                                                   int k,
                                                                   int ef_search) const {
  if (enterpoint_ < 0 || k <= 0) {
    return {{}, {}};
  }
  if (static_cast<int>(query.size()) != dimension_) {
    throw std::invalid_argument("query size must equal index dimension");
  }

  ef_search = std::max(ef_search, k);

  int curr = enterpoint_;
  for (int l = max_level_; l > 0; --l) {
    curr = GreedySearchLevel(query.data(), curr, l);
  }

  std::vector<DistNode> result = SearchLayer(query.data(), {curr}, ef_search, 0);

  int out_k = std::min(k, static_cast<int>(result.size()));
  std::vector<float> dists;
  std::vector<int> ids;
  dists.reserve(static_cast<size_t>(out_k));
  ids.reserve(static_cast<size_t>(out_k));
  for (int i = 0; i < out_k; ++i) {
    dists.push_back(result[static_cast<size_t>(i)].dist);
    ids.push_back(nodes_[static_cast<size_t>(result[static_cast<size_t>(i)].index)].id);
  }
  return {dists, ids};
}
