#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace hnswlib {
template <typename T> class HierarchicalNSW;
template <typename T> class SpaceInterface;
}  // namespace hnswlib

// Distance space the router uses to navigate the HNSW and rank shards. Must
// match the space the index was *built* with by gp-ann's BuildGPIndex:
//   kInnerProduct -> release_mips build (MIPS_DISTANCE=ON): ms_marco, tripclick
//   kL2           -> release_l2 build  (MIPS_DISTANCE=OFF): deep1b-*
// For unit-normalized data the orderings coincide, but routing points are
// cluster centroids (not unit-norm), so matching the build metric matters.
enum class HnswMetric { kL2, kInnerProduct };

// Lenient parse: "l2" -> kL2, anything else ("ip"/"mips"/...) -> kInnerProduct.
inline HnswMetric ParseHnswMetric(const std::string& s) {
  return (s == "l2" || s == "L2") ? HnswMetric::kL2 : HnswMetric::kInnerProduct;
}

// Shard voting scheme over the retrieved routing points. Mirrors gp-ann's
// HNSWRouter (gp-ann/src/hnsw_router.h):
//   kMin       -> RoutingQuery: every shard ordered by its nearest routing
//                 point (min distance). gp-ann's default; IMPRESS legacy.
//   kFrequency -> FrequencyQuery: the #1 probe is the shard owning the MOST
//                 retrieved points (argmax frequency, ties by lowest id); every
//                 other shard is ordered by min distance. Frequency decides only
//                 the single top shard, not the whole ordering.
//   kWeighted  -> every retrieved routing point votes with
//                 exp(-alpha * (distance - nearest_distance)); shards are ordered
//                 by their total vote.
//   kWeightedNormalized -> kWeighted divided by the shard's total number of
//                 routing points, to compensate for representation-size bias.
//   kCombined  -> nearest-centroid evidence plus beta times the normalized
//                 weighted vote. beta=0 reduces to nearest-centroid ranking.
enum class VoteMode {
  kMin,
  kFrequency,
  kWeighted,
  kWeightedNormalized,
  kCombined
};

inline VoteMode ParseVoteMode(const std::string& s) {
  if (s == "freq" || s == "frequency") return VoteMode::kFrequency;
  if (s == "weighted") return VoteMode::kWeighted;
  if (s == "weighted-norm" || s == "weighted-normalized")
    return VoteMode::kWeightedNormalized;
  if (s == "combined") return VoteMode::kCombined;
  return VoteMode::kMin;
}

// HNSW-based shard router. Loads an HNSW index and a routing-point->shard
// partition produced offline by gp-ann's BuildGPIndex binary. Exposes a
// Search(query, n_probe) interface returning the probed shard ids.
class HnswRouter {
 public:
  HnswRouter(const std::string& hnsw_index_path,
             const std::string& routing_partition_path,
             int dimension,
             int num_voting_neighbors = 60,
             int ef_search = 200,
             HnswMetric metric = HnswMetric::kInnerProduct,
             VoteMode vote = VoteMode::kMin,
             double alpha = 1.0,
             double beta = 1.0);
  ~HnswRouter();

  HnswRouter(const HnswRouter&) = delete;
  HnswRouter& operator=(const HnswRouter&) = delete;

  // Top n_probe shards under the active vote mode, using
  // `num_voting_neighbors` retrieved routing points.
  std::vector<int> Search(const std::vector<float>& query, int n_probe) const;

  // Diagnostic baseline: exhaustively score every routing point, then apply
  // the same voting rule as Search(). This isolates HNSW approximation from
  // partitioning/probing error and is intended for offline evaluation only.
  std::vector<int> ExactSearch(const std::vector<float>& query,
                               int n_probe) const;

  // Diagnostic: full ordering (best first) of every shard that received at
  // least one vote from the retrieved routing points. Shards with no retrieved
  // routing point are omitted. Used to locate where a target shard ranks in the
  // router's ordering.
  std::vector<int> RankedShards(const std::vector<float>& query) const;

  int num_clusters() const { return num_shards_; }
  int dimension() const { return dimension_; }

 private:
  // Full ordering (best first) of all shards under the active vote mode; voted
  // shards first, unvoted appended. *num_voted (if non-null) gets the count of
  // shards that received >=1 vote. Shared by Search and RankedShards.
  std::vector<int> OrderShards(const std::vector<float>& query,
                               int* num_voted) const;
  std::vector<int> OrderShardsFromNeighbors(
      const std::vector<std::pair<float, int>>& neighbors,
      int* num_voted) const;
  void EnsureExactRoutingPoints() const;

  int dimension_;
  int num_voting_neighbors_;
  int num_shards_;
  VoteMode vote_;
  double alpha_;
  double beta_;
  std::vector<int> routing_partition_;  // routing_point_id -> shard_id
  std::vector<int> routing_point_count_;  // shard_id -> total routing points
  std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_;
  mutable std::once_flag exact_points_once_;
  mutable std::vector<float> exact_routing_points_;
};
