#pragma once

#include "ivf_types.h"

#include <vector>

void AppendToInvertedLists(std::vector<InvertedList> *lists,
                           int dimension,
                           const std::vector<float> &vectors,
                           int n_vectors,
                           const std::vector<int> &assignments,
                           const std::vector<int> *ids = nullptr);

std::vector<InvertedList> BuildInvertedLists(int n_clusters,
                                             int dimension,
                                             const std::vector<float> &vectors,
                                             int n_vectors,
                                             const std::vector<int> &assignments,
                                             const std::vector<int> *ids = nullptr);
