#pragma once

#include <vector>

double RecallAtK(const std::vector<int> &approx, const std::vector<int> &truth, int k);
double MRRAtK(const std::vector<int> &approx, const std::vector<int> &truth, int k);
