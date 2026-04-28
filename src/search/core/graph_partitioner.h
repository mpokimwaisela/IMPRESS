#pragma once

#include <string>
#include <vector>

// Point-to-cluster assignments produced offline by the gp-ann BuildGPIndex
// binary. The on-disk format is metis-style: one int per line (the cluster
// ID), length N.
class GraphPartitionAssignments {
 public:
  // Load assignments from `path`. If `expected_n_points` > 0, validates that
  // the file contains exactly that many entries.
  static GraphPartitionAssignments LoadFromFile(const std::string& path,
                                                int expected_n_points = -1);

  int num_clusters() const { return num_clusters_; }
  int num_points() const { return static_cast<int>(assignments_.size()); }
  const std::vector<int>& assignments() const { return assignments_; }

 private:
  int num_clusters_ = 0;
  std::vector<int> assignments_;
};

// Overlapping clusters produced by BuildGPIndex with --overlap F > 0. A point
// may appear in multiple clusters. On-disk format (text):
//   line 1: "<num_clusters> <num_points>"
//   line 2..num_clusters+1: space-separated point IDs for that cluster
class OverlappingClusters {
 public:
  static OverlappingClusters LoadFromFile(const std::string& path,
                                          int expected_n_points = -1);

  int num_clusters() const { return static_cast<int>(clusters_.size()); }
  int num_points() const { return num_points_; }
  size_t total_assignments() const { return total_assignments_; }
  const std::vector<std::vector<int>>& clusters() const { return clusters_; }
  const std::vector<int>& cluster(int c) const { return clusters_.at(c); }

 private:
  int num_points_ = 0;
  size_t total_assignments_ = 0;
  std::vector<std::vector<int>> clusters_;
};
