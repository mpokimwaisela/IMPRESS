// transform.cpp
#include <cstdint>
#include <cstring>
#include "matrixShapeTransform.h"
#include <cassert>

void TransformRowMajorToBlockRowMajor(
    const uint32_t* mat,        // input: size n × m, row-major
    uint32_t* matBlocked,       // output: size n × m, block-row-major
    uint32_t n, uint32_t m, uint32_t s
) {
    assert(m % s == 0);
    uint32_t b = m / s;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (uint32_t row = 0; row < n; ++row) {
        for (uint32_t blk = 0; blk < s; ++blk) {
            std::memcpy(
                matBlocked + (static_cast<size_t>(blk) * n + row) * b,
                mat + static_cast<size_t>(row) * m + static_cast<size_t>(blk) * b,
                b * sizeof(uint32_t));
        }
    }
}
