#pragma once

#include <vector>

std::vector<int> AssignVectorsToCentroids(const std::vector<float> &vectors,
                                          int n_vectors,
                                          int dimension,
                                          const std::vector<float> &centroids,
                                          int n_clusters);
