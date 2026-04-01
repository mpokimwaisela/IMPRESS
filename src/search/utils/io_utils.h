#pragma once

#include <string>
#include <vector>

std::vector<float> LoadF32Matrix(const std::string &path, int *out_rows, int *out_dim,
                                 int max_rows = -1);
void WriteF32Matrix(const std::string &path,
                    const std::vector<float> &data,
                    int rows,
                    int dim);
std::vector<std::vector<int>> LoadQrelsInt(const std::string &path, int n_queries);
