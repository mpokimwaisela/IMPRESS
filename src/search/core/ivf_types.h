#pragma once

#include <vector>

struct InvertedList {
    std::vector<int> ids;
    std::vector<float> vectors; // Flattened (count * dimension)
};
