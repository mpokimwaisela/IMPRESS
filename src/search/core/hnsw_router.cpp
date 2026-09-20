#include "hnsw_router.h"

#include "hnswlib/hnswlib.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

std::vector<int> LoadRoutingPartition(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("HnswRouter: cannot open routing partition: " +
                             path);
  }
  std::vector<int> out;
  int v;
  while (in >> v) out.push_back(v);
  if (out.empty()) {
    throw std::runtime_error("HnswRouter: empty routing partition: " + path);
  }
  return out;
}

}  // namespace

HnswRouter::HnswRouter(const std::string& hnsw_index_path,
                       const std::string& routing_partition_path,
                       int dimension,
                       int num_voting_neighbors,
                       int ef_search,
                       HnswMetric metric,
                       VoteMode vote,
                       double alpha,
                       double beta)
    : dimension_(dimension),
      num_voting_neighbors_(num_voting_neighbors),
      vote_(vote),
      alpha_(alpha),
      beta_(beta) {
  if (dimension_ <= 0) throw std::invalid_argument("dimension must be positive");
  if (num_voting_neighbors_ <= 0)
    throw std::invalid_argument("num_voting_neighbors must be positive");
  if (!std::isfinite(alpha_) || alpha_ < 0.0)
    throw std::invalid_argument("alpha must be finite and non-negative");
  if (!std::isfinite(beta_) || beta_ < 0.0)
    throw std::invalid_argument("beta must be finite and non-negative");

  routing_partition_ = LoadRoutingPartition(routing_partition_path);

  int max_shard = routing_partition_[0];
  for (int s : routing_partition_) {
    if (s < 0) {
      throw std::runtime_error("HnswRouter: negative shard ID in routing partition");
    }
    if (s > max_shard) max_shard = s;
  }
  num_shards_ = max_shard + 1;
  routing_point_count_.assign(num_shards_, 0);
  for (int s : routing_partition_) routing_point_count_[s] += 1;

  // The space must match how gp-ann serialized the index (graph links were
  // built with that metric). hnswlib's InnerProductDistance returns 1 - IP, so
  // smaller = higher IP -> the min-distance shard voting below still means
  // "highest-IP routing point wins" with no change to Search().
  if (metric == HnswMetric::kInnerProduct) {
    space_ = std::make_unique<hnswlib::InnerProductSpace>(dimension_);
  } else {
    space_ = std::make_unique<hnswlib::L2Space>(dimension_);
  }
  hnsw_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(),
                                                            hnsw_index_path);
  hnsw_->setEf(static_cast<size_t>(ef_search));
}

HnswRouter::~HnswRouter() = default;

std::vector<int> HnswRouter::OrderShards(const std::vector<float>& query,
                                         int* num_voted) const {
  if (static_cast<int>(query.size()) != dimension_) {
    throw std::invalid_argument("HnswRouter::OrderShards: query dim mismatch");
  }
  auto pq = hnsw_->searchKnn(query.data(),
                             static_cast<size_t>(num_voting_neighbors_));

  std::vector<std::pair<float, int>> neighbors;
  neighbors.reserve(static_cast<size_t>(num_voting_neighbors_));
  while (!pq.empty()) {
    auto [dist, point_id] = pq.top();
    pq.pop();
    neighbors.emplace_back(dist, routing_partition_[point_id]);
  }
  return OrderShardsFromNeighbors(neighbors, num_voted);
}

std::vector<int> HnswRouter::OrderShardsFromNeighbors(
    const std::vector<std::pair<float, int>>& neighbors,
    int* num_voted) const {

  std::vector<float> min_dist(num_shards_, std::numeric_limits<float>::max());
  std::vector<int> frequency(num_shards_, 0);
  int voted_count = 0;
  for (const auto& [dist, s] : neighbors) {
    if (frequency[s] == 0) ++voted_count;
    if (dist < min_dist[s]) min_dist[s] = dist;
    frequency[s] += 1;
  }
  if (num_voted) *num_voted = voted_count;

  std::vector<int> order(num_shards_);
  for (int i = 0; i < num_shards_; ++i) order[i] = i;

  // gp-ann RoutingQuery: every shard by min distance (unvoted = max -> last).
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return min_dist[a] < min_dist[b]; });

  // gp-ann FrequencyQuery: move the single highest-frequency shard to the front
  // (argmax frequency, ties by lowest id); the rest stay in min-distance order.
  if (vote_ == VoteMode::kFrequency && voted_count > 0) {
    int hf = 0;
    for (int s = 1; s < num_shards_; ++s)
      if (frequency[s] > frequency[hf]) hf = s;
    auto it = std::find(order.begin(), order.end(), hf);
    if (it != order.end()) {
      order.erase(it);
      order.insert(order.begin(), hf);
    }
  } else if ((vote_ == VoteMode::kWeighted ||
              vote_ == VoteMode::kWeightedNormalized ||
              vote_ == VoteMode::kCombined) &&
             !neighbors.empty()) {
    const float nearest_dist = min_dist[order.front()];
    std::vector<double> score(num_shards_, 0.0);
    for (const auto& [dist, s] : neighbors)
      score[s] += std::exp(-alpha_ * (dist - nearest_dist));
    if (vote_ == VoteMode::kWeightedNormalized) {
      for (int s = 0; s < num_shards_; ++s)
        if (routing_point_count_[s] > 0)
          score[s] /= routing_point_count_[s];
    } else if (vote_ == VoteMode::kCombined) {
      const double avg_routing_points =
          static_cast<double>(routing_partition_.size()) / num_shards_;
      for (int s = 0; s < num_shards_; ++s) {
        if (frequency[s] == 0) continue;
        const double closest =
            std::exp(-alpha_ * (min_dist[s] - nearest_dist));
        const double normalized_vote =
            score[s] * avg_routing_points / routing_point_count_[s];
        score[s] = closest + beta_ * normalized_vote;
      }
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (score[a] != score[b]) return score[a] > score[b];
      if ((frequency[a] > 0) != (frequency[b] > 0))
        return frequency[a] > 0;
      if (min_dist[a] != min_dist[b]) return min_dist[a] < min_dist[b];
      return a < b;
    });
  }
  return order;
}

void HnswRouter::EnsureExactRoutingPoints() const {
  std::call_once(exact_points_once_, [&]() {
    const size_t point_count = routing_partition_.size();
    exact_routing_points_.resize(point_count * static_cast<size_t>(dimension_));
    for (size_t point_id = 0; point_id < point_count; ++point_id) {
      const auto point = hnsw_->getDataByLabel<float>(point_id);
      if (point.size() != static_cast<size_t>(dimension_)) {
        throw std::runtime_error(
            "HnswRouter: routing-point dimension mismatch in index");
      }
      std::copy(point.begin(), point.end(),
                exact_routing_points_.begin() + point_id * dimension_);
    }
  });
}

std::vector<int> HnswRouter::ExactSearch(const std::vector<float>& query,
                                         int n_probe) const {
  if (static_cast<int>(query.size()) != dimension_) {
    throw std::invalid_argument("HnswRouter::ExactSearch: query dim mismatch");
  }
  if (n_probe <= 0) return {};
  if (n_probe > num_shards_) n_probe = num_shards_;

  EnsureExactRoutingPoints();
  const auto distance = space_->get_dist_func();
  const void* distance_param = space_->get_dist_func_param();
  std::vector<std::pair<float, int>> nearest;
  nearest.reserve(routing_partition_.size());
  for (size_t point_id = 0; point_id < routing_partition_.size(); ++point_id) {
    const float* point = exact_routing_points_.data() + point_id * dimension_;
    nearest.emplace_back(
        distance(query.data(), point, distance_param),
        static_cast<int>(point_id));
  }

  const size_t keep = std::min(static_cast<size_t>(num_voting_neighbors_),
                               nearest.size());
  auto by_distance = [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  };
  if (keep < nearest.size()) {
    std::nth_element(nearest.begin(), nearest.begin() + keep, nearest.end(),
                     by_distance);
    nearest.resize(keep);
  }
  std::sort(nearest.begin(), nearest.end(), by_distance);

  std::vector<std::pair<float, int>> neighbors;
  neighbors.reserve(nearest.size());
  for (const auto& [dist, point_id] : nearest) {
    neighbors.emplace_back(dist, routing_partition_[point_id]);
  }
  std::vector<int> order = OrderShardsFromNeighbors(neighbors, nullptr);
  order.resize(static_cast<size_t>(n_probe));
  return order;
}

std::vector<int> HnswRouter::Search(const std::vector<float>& query,
                                    int n_probe) const {
  if (n_probe <= 0) return {};
  if (n_probe > num_shards_) n_probe = num_shards_;
  std::vector<int> order = OrderShards(query, nullptr);
  order.resize(n_probe);
  return order;
}

std::vector<int> HnswRouter::RankedShards(
    const std::vector<float>& query) const {
  int num_voted = 0;
  std::vector<int> order = OrderShards(query, &num_voted);
  order.resize(num_voted);  // keep only shards that received a vote
  return order;
}
