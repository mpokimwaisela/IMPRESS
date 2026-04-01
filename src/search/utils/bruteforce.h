#pragma once

#include <string>
#include <vector>

std::vector<int> BruteForceTopK(const std::vector<float> &data,
                                int n_samples,
                                int dimension,
                                const float *query,
                                int k,
                                const std::string &metric);
