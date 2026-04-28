#include "hnsw_router.h"

#include "hnswlib/hnswlib.h"

#include <algorithm>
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
                       int ef_search)
    : dimension_(dimension),
      num_voting_neighbors_(num_voting_neighbors) {
  if (dimension_ <= 0) throw std::invalid_argument("dimension must be positive");
  if (num_voting_neighbors_ <= 0)
    throw std::invalid_argument("num_voting_neighbors must be positive");

  routing_partition_ = LoadRoutingPartition(routing_partition_path);

  int max_shard = routing_partition_[0];
  for (int s : routing_partition_) {
    if (s < 0) {
      throw std::runtime_error("HnswRouter: negative shard ID in routing partition");
    }
    if (s > max_shard) max_shard = s;
  }
  num_shards_ = max_shard + 1;

  space_ = std::make_unique<hnswlib::L2Space>(dimension_);
  hnsw_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(),
                                                            hnsw_index_path);
  hnsw_->setEf(static_cast<size_t>(ef_search));
}

HnswRouter::~HnswRouter() = default;

std::vector<int> HnswRouter::Search(const std::vector<float>& query,
                                    int n_probe) const {
  if (static_cast<int>(query.size()) != dimension_) {
    throw std::invalid_argument("HnswRouter::Search: query dim mismatch");
  }
  if (n_probe <= 0) return {};
  if (n_probe > num_shards_) n_probe = num_shards_;

  auto pq = hnsw_->searchKnn(query.data(),
                             static_cast<size_t>(num_voting_neighbors_));

  std::vector<float> min_dist(num_shards_,
                              std::numeric_limits<float>::max());
  while (!pq.empty()) {
    auto [dist, point_id] = pq.top();
    pq.pop();
    const int shard = routing_partition_[point_id];
    if (dist < min_dist[shard]) min_dist[shard] = dist;
  }

  std::vector<int> shards(num_shards_);
  for (int i = 0; i < num_shards_; ++i) shards[i] = i;

  if (n_probe < num_shards_) {
    std::nth_element(shards.begin(), shards.begin() + n_probe, shards.end(),
                     [&](int a, int b) { return min_dist[a] < min_dist[b]; });
    shards.resize(n_probe);
  }
  std::sort(shards.begin(), shards.end(),
            [&](int a, int b) { return min_dist[a] < min_dist[b]; });
  return shards;
}
