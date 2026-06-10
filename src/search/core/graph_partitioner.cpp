#include "graph_partitioner.h"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

OverlappingClusters OverlappingClusters::LoadFromFile(
    const std::string& path, int expected_n_points) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("OverlappingClusters: cannot open " + path);
  }

  int num_clusters = 0;
  int num_points = 0;
  if (!(in >> num_clusters >> num_points) || num_clusters <= 0 ||
      num_points <= 0) {
    throw std::runtime_error(
        "OverlappingClusters: bad header in " + path);
  }
  in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

  OverlappingClusters out;
  out.num_points_ = num_points;
  out.clusters_.resize(num_clusters);

  std::string line;
  for (int c = 0; c < num_clusters; ++c) {
    if (!std::getline(in, line)) {
      throw std::runtime_error(
          "OverlappingClusters: truncated file (cluster " +
          std::to_string(c) + ") in " + path);
    }
    std::istringstream iss(line);
    int pid;
    while (iss >> pid) {
      if (pid < 0 || pid >= num_points) {
        throw std::runtime_error(
            "OverlappingClusters: point ID out of range in " + path);
      }
      out.clusters_[c].push_back(pid);
      out.total_assignments_++;
    }
  }

  if (expected_n_points > 0 && num_points != expected_n_points) {
    throw std::runtime_error(
        "OverlappingClusters: expected " +
        std::to_string(expected_n_points) + " points, file says " +
        std::to_string(num_points));
  }
  return out;
}
