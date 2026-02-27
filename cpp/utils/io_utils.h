#pragma once

#include <string>
#include <vector>

std::vector<float> LoadF32Matrix(const std::string &path, int *out_rows, int *out_dim,
                                 int max_rows = -1);
std::vector<std::vector<int>> LoadQrelsInt(const std::string &path, int n_queries);
