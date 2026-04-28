#pragma once

#include <memory>
#include <string>
#include <vector>

namespace hnswlib {
template <typename T> class HierarchicalNSW;
class L2Space;
}  // namespace hnswlib

// HNSW-based shard router. Loads an HNSW index and a routing-point->shard
// partition produced offline by gp-ann's BuildGPIndex binary. Matches
// CentroidIndex::Search signature so verify.cpp can swap routers at runtime.
class HnswRouter {
 public:
  HnswRouter(const std::string& hnsw_index_path,
             const std::string& routing_partition_path,
             int dimension,
             int num_voting_neighbors = 60,
             int ef_search = 200);
  ~HnswRouter();

  HnswRouter(const HnswRouter&) = delete;
  HnswRouter& operator=(const HnswRouter&) = delete;

  // Top n_probe shards sorted by min HNSW distance across
  // `num_voting_neighbors` retrieved routing points.
  std::vector<int> Search(const std::vector<float>& query, int n_probe) const;

  int num_clusters() const { return num_shards_; }
  int dimension() const { return dimension_; }

 private:
  int dimension_;
  int num_voting_neighbors_;
  int num_shards_;
  std::vector<int> routing_partition_;  // routing_point_id -> shard_id
  std::unique_ptr<hnswlib::L2Space> space_;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_;
};
