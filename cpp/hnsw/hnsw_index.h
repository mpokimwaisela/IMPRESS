#pragma once

#include <random>
#include <string>
#include <utility>
#include <vector>

class HNSWIndex {
 public:
  HNSWIndex(int dimension,
            int m = 16,
            int ef_construction = 200,
            std::string metric = "l2",
            unsigned int seed = 42);

  void Add(const std::vector<float> &vectors,
           int n_vectors,
           const std::vector<int> *ids = nullptr);

  std::pair<std::vector<float>, std::vector<int>> Search(const std::vector<float> &query,
                                                          int k,
                                                          int ef_search = 64) const;

  int Size() const { return static_cast<int>(nodes_.size()); }

 private:
  struct Node {
    int id = -1;
    int level = 0;
    std::vector<std::vector<int>> neighbors;
  };

  struct DistNode {
    float dist = 0.0f;
    int index = -1;
  };

  struct CandidateMinCmp {
    bool operator()(const DistNode &a, const DistNode &b) const {
      return a.dist > b.dist;
    }
  };

  struct TopMaxCmp {
    bool operator()(const DistNode &a, const DistNode &b) const {
      return a.dist < b.dist;
    }
  };

  float Distance(const float *a, const float *b) const;
  float DistanceToNode(const float *query, int node_index) const;
  float DistanceBetweenNodes(int a, int b) const;

  int SampleLevel();
  int GreedySearchLevel(const float *query, int entry, int layer) const;
  std::vector<DistNode> SearchLayer(const float *query,
                                    const std::vector<int> &entry_points,
                                    int ef,
                                    int layer) const;

  std::vector<int> SelectNeighborsHeuristic(const std::vector<DistNode> &candidates,
                                            int query_node_index,
                                            int max_neighbors,
                                            bool keep_pruned = true) const;
  void PruneNodeNeighbors(int node_index, int layer, int max_neighbors);
  void AddPoint(const float *vec, int id);

  int dimension_;
  int m_;
  int max_m0_;
  int ef_construction_;
  std::string metric_;

  std::vector<float> data_;
  std::vector<Node> nodes_;

  int enterpoint_;
  int max_level_;

  mutable std::uniform_real_distribution<float> unif_;
  std::mt19937 rng_;
};
